"""Ground-truth-selected 15-second demos, separate from benchmark scoring."""
import json
import subprocess

import torch
from demo_video import scan_labels, select_clip, render_frame, ffmpeg_executable


@torch.inference_mode()
def export_videos(model, dataset, threshold, device, amp, output):
    # Lazy import avoids a circular module import during training.
    from cnn3d.train import native_probability
    directory = output/'videos';directory.mkdir(exist_ok=True)
    model.eval()
    for vi,seq in enumerate(dataset.sequences):
        category,video = seq.path.parent.name,seq.path.name
        states,_ = scan_labels(seq)
        clip = select_clip(seq.frame_ids,states,fps=10)
        meta = dict(category=category,video=video,fps=10,
            timing_note='Presentation playback; source recording FPS is not supplied.',
            model_used_for_clip_selection=False,benchmark_metrics_changed=False)
        if clip is None:
            meta.update(status='skipped',reason='No supported labelled 5s quiet + 10s foreground clip')
        else:
            path = directory/f'{category}_{video}.mp4'
            encoder = None
            for i,fid in enumerate(clip['frame_ids']):
                sample = seq.load_frame(fid)
                tensor = dataset.clip_for(vi,fid).unsqueeze(0)
                probability = native_probability(model,tensor,sample['mask'].shape,device,amp)
                canvas = render_frame(sample,probability>=threshold,i,10,clip)
                if encoder is None:
                    encoder = subprocess.Popen([ffmpeg_executable(),'-y','-loglevel','error',
                        '-f','rawvideo','-pix_fmt','rgb24','-s',f'{canvas.shape[1]}x{canvas.shape[0]}',
                        '-r','10','-i','-','-an','-c:v','libx264','-crf','24',
                        '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],
                        stdin=subprocess.PIPE,stderr=subprocess.PIPE)
                encoder.stdin.write(canvas.tobytes())
            if encoder:
                encoder.stdin.close();error=encoder.stderr.read().decode()
                if encoder.wait():raise RuntimeError(error)
            meta.update(clip,status='created',file=path.name,duration_seconds=15)
        (directory/f'{category}_{video}.json').write_text(json.dumps(meta,indent=2)+'\n')
