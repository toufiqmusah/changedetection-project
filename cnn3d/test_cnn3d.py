"""Small CPU checks; no CDnet download needed."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from cnn3d.data import history_ids, VideoClips
from cnn3d.model import SmallResEncUNet, masked_loss


def tiny_video(root, category, video):
    path = Path(root)/category/video
    (path/'input').mkdir(parents=True);(path/'groundtruth').mkdir()
    (path/'temporalROI.txt').write_text('3 6')
    Image.fromarray(np.full((17,25),255,np.uint8)).save(path/'ROI.bmp')
    for fid in range(1,7):
        Image.fromarray(np.full((17,25,3),fid*30,np.uint8)).save(path/'input'/f'in{fid:06}.jpg')
        labels = np.zeros((17,25),np.uint8)
        labels[:2] = 85;labels[2:4] = 170;labels[4:6] = 50
        labels[8:13,10:15] = 255
        if fid==4:labels[:]=170
        Image.fromarray(labels).save(path/'groundtruth'/f'gt{fid:06}.png')
    return path


class CNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_32_and_64_frames_odd_spatial_sizes_and_backward(self):
        model = SmallResEncUNet(base_channels=2)
        for frames in [32,64]:
            clip = torch.randn(1,3,frames,17,25,requires_grad=True)
            output = model(clip)
            self.assertEqual(tuple(output.shape),(1,1,17,25))
            loss = masked_loss(output,torch.zeros_like(output),torch.ones_like(output))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(clip.grad).all())
            self.assertGreater(float(clip.grad[:,:,0].abs().sum()),0)
            model.zero_grad(set_to_none=True)

    def test_encoder_reduces_time_as_well_as_space(self):
        model = SmallResEncUNet(base_channels=2)
        x = torch.randn(1,3,64,32,48)
        depths=[]
        for stage in model.encoder:
            x=stage(x);depths.append(x.shape[2])
        self.assertEqual(depths,[64,32,16,8])

    def test_ignored_pixels_do_not_change_loss_or_receive_gradient(self):
        logits=torch.randn(2,1,8,9,requires_grad=True)
        target=torch.zeros_like(logits);valid=torch.ones_like(logits)
        valid[:,:,:,4:]=0
        initial=masked_loss(logits,target,valid)
        changed=logits.detach().clone();changed[:,:,:,4:]=1000
        altered_target=target.clone();altered_target[:,:,:,4:]=1
        self.assertAlmostEqual(float(initial.detach()),float(masked_loss(changed,altered_target,valid)),places=6)
        initial.backward()
        self.assertEqual(float(logits.grad[:,:,:,4:].abs().sum()),0)

    def test_loss_includes_soft_dice_and_empty_masks_are_zero(self):
        scores=torch.zeros(1,1,2,2,requires_grad=True)
        target=torch.tensor([[[[1.,0.],[0.,0.]]]])
        valid=torch.ones_like(scores)
        bce=masked_loss(scores,target,valid,dice_weight=0)
        expected=1-(2*.5+1)/(2+1+1)
        self.assertAlmostEqual(float((masked_loss(scores,target,valid)-bce).detach()),expected,places=6)
        empty=masked_loss(scores,target,valid*0)
        empty.backward()
        self.assertEqual(float(empty.detach()),0)
        self.assertEqual(float(scores.grad.abs().sum()),0)
        # Half-precision input must still produce a finite FP32 reduction.
        self.assertEqual(masked_loss(scores.half(),target.half(),valid.half()).dtype,torch.float32)

    def test_causal_history_and_start_clamping(self):
        seq=SimpleNamespace(inputs={i:None for i in range(1,201)})
        ids=history_ids(seq,200,64,2)
        self.assertEqual((ids[0],ids[-1],len(ids)),(74,200,64))
        self.assertTrue(all(i<=200 for i in ids))
        self.assertEqual(history_ids(seq,3,4,2),[1,1,1,3])

    def test_loader_labels_and_history_do_not_use_future_or_labels_as_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path=tiny_video(directory,'baseline','train')
            config={'categories':{'baseline':{'train':['train']}}}
            data=VideoClips(directory,config,['baseline'],'train',0,size=(17,25),clip_length=32)
            self.assertEqual([r['frame_id'] for r in data.manifest],[3,5,6])
            clip,target,valid,_=data[0]
            self.assertEqual(tuple(clip.shape),(3,32,17,25))
            self.assertFalse(bool(valid[:,:4].any()))
            self.assertEqual(float(target[:,4:6].sum()),0)  # shadow -> background
            self.assertTrue(bool(valid[:,4:6].all()))
            old=clip.clone()
            Image.fromarray(np.full((17,25),255,np.uint8)).save(path/'groundtruth'/'gt000003.png')
            new_clip,new_target,_,_=data[0]
            torch.testing.assert_close(old,new_clip)
            self.assertGreater(float(new_target.sum()),float(target.sum()))
            self.assertLessEqual(float(clip.max()),.36)  # frame 3, never future frame 6


if __name__=='__main__':unittest.main()
