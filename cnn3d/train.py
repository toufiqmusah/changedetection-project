"""Train one small 3D U-Net, select on validation, then test held-out videos."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cnn3d.data import VideoClips
from cnn3d.model import SmallResEncUNet, masked_loss
from cnn3d.report import panel, figures
from project_utils import load_splits, confusion_counts, metrics, write_csv, LABEL_POLICY

ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path, value):
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def save_checkpoint(path, value):
    temp = path.with_suffix('.tmp.pt')
    torch.save(value, temp)
    temp.replace(path)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def make_loader(dataset, batch_size, workers, device, generator=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=generator is not None,
        generator=generator, num_workers=workers, pin_memory=device.type=='cuda',
        persistent_workers=workers>0)


@torch.inference_mode()
def native_probability(model, clip, shape, device, amp):
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        logits = model(clip.to(device, non_blocking=True))
    logits = F.interpolate(logits.float(), size=shape, mode='bilinear', align_corners=False)
    probability = torch.sigmoid(logits)[0,0].cpu().numpy()
    if not np.isfinite(probability).all():
        raise RuntimeError('Nonfinite validation/test probabilities')
    return probability


@torch.inference_mode()
def evaluate(model, dataset, loader, thresholds, device, amp, output=None):
    model.eval()
    totals = [np.zeros(4, dtype=np.int64) for _ in thresholds]
    per_video, per_frame = {}, []
    # Example selection is fixed by video/time, never prediction quality.
    example_ids = set()
    for vi in range(len(dataset.sequences)):
        indices = [i for i,(v,_) in enumerate(dataset.examples) if v==vi]
        example_ids.update(indices[k] for k in np.linspace(0,len(indices)-1,min(3,len(indices)),dtype=int))
    for step, (clip, _, _, indices) in enumerate(loader, 1):
        index = int(indices.item())
        target, valid = dataset.native_target(index)
        start = perf_counter()
        probability = native_probability(model, clip, target.shape, device, amp)
        counts = [confusion_counts(target[valid], probability[valid]>=threshold) for threshold in thresholds]
        for total,count in zip(totals,counts): total += count
        if output is not None:
            meta = dataset.manifest[index]
            key = (meta['category'],meta['video'])
            per_video.setdefault(key,np.zeros(4,dtype=np.int64))[:] += counts[0]
            per_frame.append(dict(category=key[0], video=key[1], frame_id=meta['frame_id'],
                                  seconds=perf_counter()-start, **metrics(counts[0])))
            if index in example_ids:
                vi,fid = dataset.examples[index]
                sample = dataset.sequences[vi].load_frame(fid)
                panel(output/'figures'/f'{key[0]}_{key[1]}_{fid:06}.png', sample,
                      probability>=thresholds[0])
        if step%50==0 or step==len(loader):
            print(f'{"Test" if output else "Validation"}: {step}/{len(loader)}',flush=True)
    if output is not None:
        write_csv(output/'test_per_frame.csv',per_frame)
        video_rows = [dict(category=c,video=v,**metrics(total)) for (c,v),total in per_video.items()]
        write_csv(output/'test_per_video.csv',video_rows)
        categories = {}
        for (category,_),total in per_video.items():
            categories.setdefault(category,np.zeros(4,dtype=np.int64))[:] += total
        rows = [dict(category=c,**metrics(total)) for c,total in categories.items()]
        write_csv(output/'test_per_category.csv',rows)
        return metrics(totals[0]), rows
    return [dict(threshold=threshold,**metrics(total)) for threshold,total in zip(thresholds,totals)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True,help='Directory containing baseline/, badWeather/, etc.')
    p.add_argument('--output',type=Path,default=ROOT/'cnn3d/results/cnn32')
    p.add_argument('--splits',type=Path,default=ROOT/'splits.json')
    p.add_argument('--categories',nargs='+',help='Default: all five conditions, one pooled model')
    p.add_argument('--clip-length',type=int,default=32,help='32 recommended; 64 also supported')
    p.add_argument('--temporal-stride',type=int,default=2)
    p.add_argument('--height',type=int,default=128)
    p.add_argument('--width',type=int,default=192)
    p.add_argument('--base-channels',type=int,default=8)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--accumulation',type=int,default=1)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--train-frames',type=int,default=300,help='Labelled frames per training video; 0 = all')
    p.add_argument('--validation-frames',type=int,default=100,help='Labelled frames per validation video; 0 = all')
    p.add_argument('--test-frames',type=int,default=0,help='0 = all labelled frames, all valid native pixels')
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--weight-decay',type=float,default=.0001)
    p.add_argument('--dice-weight',type=float,default=1.)
    p.add_argument('--thresholds',type=float,nargs='+',default=[.05,.1,.2,.3,.5,.7,.9])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--amp',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--resume',type=Path,help='Resume last.pt; with --eval-only load best.pt')
    p.add_argument('--eval-only',action='store_true')
    p.add_argument('--no-video',action='store_true')
    a = p.parse_args()
    if min(a.clip_length,a.temporal_stride,a.batch_size,a.accumulation,a.epochs,a.base_channels)<1 or min(a.height,a.width)<8:
        p.error('Positive clip/batch/epoch settings and height,width >= 8 required')
    if min(a.train_frames,a.validation_frames,a.test_frames,a.workers,a.seed)<0 or a.lr<=0 or min(a.weight_decay,a.dice_weight)<0:
        p.error('Invalid frame, worker or optimizer settings')
    if not a.thresholds or any(not 0<=t<=1 for t in a.thresholds): p.error('Thresholds must be in [0,1]')
    if a.eval_only and not a.resume: p.error('--eval-only requires --resume best.pt')
    checkpoint = torch.load(a.resume,map_location='cpu',weights_only=False) if a.resume else None
    split_config = load_splits(a.splits)
    a.categories = a.categories or list(split_config['categories'])
    if len(set(a.categories))!=len(a.categories) or any(c not in split_config['categories'] for c in a.categories):
        p.error('Use distinct categories from splits.json')
    source = hashlib.sha256(b''.join((ROOT/name).read_bytes() for name in
        ['cnn3d/model.py','cnn3d/data.py','cnn3d/train.py','dataloader.py'])).hexdigest()[:16]
    config = {key:value for key,value in vars(a).items() if key not in
        ['data_root','output','splits','resume','eval_only','epochs','device','workers','no_video','test_frames']}
    config.update(split_config=split_config,source_id=source,label_policy=LABEL_POLICY,
                  protocol='five_conditions_cnn3d_v2',pooling='one model for all selected categories')
    if checkpoint:
        if not a.eval_only and a.epochs < checkpoint['epoch']:
            p.error('--epochs is a total and must be at least the resumed epoch')
        if a.eval_only:
            config = checkpoint['config']
            if config['source_id']!=source: p.error('Checkpoint input/model source differs')
            for key,value in config.items():
                if hasattr(a,key):setattr(a,key,value)
            split_config = config['split_config']
        elif config!=checkpoint['config']:
            p.error('Resume settings differ; reuse the original training/clip/split settings')
    if a.output.exists() and not a.resume: p.error('Output exists; choose a fresh path or --resume')
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'figures').mkdir(exist_ok=True)
    atomic_json(a.output/'config.json',dict(**config,data_root=str(a.data_root.resolve()),
        epochs_requested=a.epochs,test_frames_requested=a.test_frames,torch_version=torch.__version__))
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    device = torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available():p.error('CUDA requested but unavailable')
    amp = a.amp and device.type=='cuda'
    model = SmallResEncUNet(a.base_channels).to(device)
    print(f'Device={device}; AMP={amp}; parameters={sum(x.numel() for x in model.parameters()):,}; '
          f'clip={a.clip_length}, source span={(a.clip_length-1)*a.temporal_stride+1}',flush=True)
    options = dict(size=(a.height,a.width),clip_length=a.clip_length,temporal_stride=a.temporal_stride)
    generator = torch.Generator().manual_seed(a.seed)
    history, search = [], []
    best_score,best_epoch,best_threshold,best_state = -1.,0,.5,None
    if not a.eval_only:
        train = VideoClips(a.data_root,split_config,a.categories,'train',a.train_frames,**options)
        validation = VideoClips(a.data_root,split_config,a.categories,'validation',a.validation_frames,**options)
        coverage_id = hashlib.sha256(json.dumps(train.manifest+validation.manifest,sort_keys=True).encode()).hexdigest()
        if checkpoint and checkpoint.get('coverage_id')!=coverage_id:
            p.error('Resume data coverage differs from the saved run')
        write_csv(a.output/'train_validation_frames.csv',train.manifest+validation.manifest)
        train_loader = make_loader(train,a.batch_size,a.workers,device,generator)
        validation_loader = make_loader(validation,1,a.workers,device)
        optimizer = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
        scaler = torch.amp.GradScaler('cuda',enabled=amp)
        start_epoch = 1
        if checkpoint:
            model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
            scaler.load_state_dict(checkpoint['scaler']);generator.set_state(checkpoint['loader_rng'])
            torch.set_rng_state(checkpoint['torch_rng'])
            if device.type=='cuda' and checkpoint['cuda_rng'] is not None:torch.cuda.set_rng_state(checkpoint['cuda_rng'],device)
            history,search = checkpoint['history'],checkpoint['search']
            best_score,best_epoch,best_threshold,best_state = [checkpoint[k] for k in
                ['best_score','best_epoch','best_threshold','best_model']]
            start_epoch = checkpoint['epoch']+1
        for epoch in range(start_epoch,a.epochs+1):
            model.train();optimizer.zero_grad(set_to_none=True)
            loss_sum,examples = 0.,0
            for step,(clip,target,valid,_) in enumerate(train_loader):
                clip=clip.to(device,non_blocking=True);target=target.to(device,non_blocking=True);valid=valid.to(device,non_blocking=True)
                group_start = (step//a.accumulation)*a.accumulation
                group_size = min(a.accumulation,len(train_loader)-group_start)
                with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                    loss = masked_loss(model(clip),target,valid,a.dice_weight)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                scaler.scale(loss/group_size).backward()
                if (step+1)%a.accumulation==0 or step+1==len(train_loader):
                    scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),1.)
                    scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                loss_sum+=float(loss.detach())*len(clip);examples+=len(clip)
                if (step+1)%25==0 or step+1==len(train_loader):
                    atomic_json(a.output/'progress.json',dict(phase='train',epoch=epoch,step=step+1,total_steps=len(train_loader)))
                    print(f'Epoch {epoch}: {step+1}/{len(train_loader)} loss={loss_sum/examples:.4f}',flush=True)
            rows = evaluate(model,validation,validation_loader,a.thresholds,device,amp)
            for row in rows:search.append(dict(epoch=epoch,**row))
            selected = max(rows,key=lambda r:(r['f1'],-abs(r['threshold']-.5)))
            history.append(dict(epoch=epoch,train_loss=loss_sum/examples,validation_f1=selected['f1'],threshold=selected['threshold']))
            if selected['f1']>best_score:
                best_score,best_epoch,best_threshold = selected['f1'],epoch,selected['threshold']
                best_state = cpu_state(model)
                save_checkpoint(a.output/'best.pt',dict(model=best_state,config=config,epoch=best_epoch,
                                threshold=best_threshold,validation_f1=best_score))
            save_checkpoint(a.output/'last.pt',dict(model=cpu_state(model),config=config,epoch=epoch,
                optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),loader_rng=generator.get_state(),coverage_id=coverage_id,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                best_score=best_score,best_epoch=best_epoch,best_threshold=best_threshold,best_model=best_state,
                history=history,search=search))
            write_csv(a.output/'training_history.csv',history);write_csv(a.output/'validation_search.csv',search)
            print(f'Epoch {epoch}: validation F1={selected["f1"]:.4f}; best epoch={best_epoch}',flush=True)
        if best_state is None:raise ValueError('No completed training checkpoint')
    else:
        if 'threshold' not in checkpoint:p.error('Evaluate best.pt, not last.pt')
        best_state,best_epoch,best_threshold,best_score = [checkpoint[k] for k in ['model','epoch','threshold','validation_f1']]
    model.load_state_dict(best_state)
    save_checkpoint(a.output/'best.pt',dict(model=best_state,config=config,epoch=best_epoch,
                    threshold=best_threshold,validation_f1=best_score))
    # Checkpoint AND threshold are frozen before any test labels are opened.
    atomic_json(a.output/'selected.json',dict(epoch=best_epoch,threshold=best_threshold,validation_f1=best_score))
    test = VideoClips(a.data_root,split_config,a.categories,'test',a.test_frames,**options)
    write_csv(a.output/'test_frames.csv',test.manifest)
    pooled,rows = evaluate(model,test,make_loader(test,1,a.workers,device),[best_threshold],device,amp,a.output)
    atomic_json(a.output/'metrics.json',dict(selected_epoch=best_epoch,threshold=best_threshold,
        validation_f1=best_score,pixel_pooled=pooled,per_category=rows,
        category_macro_f1=float(np.mean([r['f1'] for r in rows])),
        test_coverage='all labelled frames' if a.test_frames==0 else 'sampled labelled frames',
        evaluation_resolution='native; bilinear logits before sigmoid/threshold; all valid pixels',
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else 0))
    figures(a.output/'figures',history,rows)
    if not a.no_video:
        from cnn3d.video import export_videos
        export_videos(model,test,best_threshold,device,amp,a.output)
    atomic_json(a.output/'progress.json',dict(phase='complete',test_f1=pooled['f1']))
    print(f'Saved {a.output}; test F1={pooled["f1"]:.4f}',flush=True)


if __name__=='__main__':main()
