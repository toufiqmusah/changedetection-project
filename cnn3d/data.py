"""Causal RGB clips; complete videos stay in their assigned role."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from dataloader import CDNetSequence


def history_ids(sequence, frame_id, clip_length=32, temporal_stride=2):
    if clip_length < 1 or temporal_stride < 1:
        raise ValueError('Clip length and temporal stride must be positive')
    first = min(sequence.inputs)
    ids = [max(first, frame_id - offset * temporal_stride)
           for offset in reversed(range(clip_length))]
    if any(i not in sequence.inputs for i in ids):
        raise ValueError(f'Missing context frame for {sequence.path}/{frame_id}')
    return ids


class VideoClips(Dataset):
    def __init__(self, root, splits, categories, role, frames=300,
                 size=(128, 192), clip_length=32, temporal_stride=2):
        if min(*size, clip_length, temporal_stride) < 1 or frames < 0:
            raise ValueError('Invalid clip, resize or frame settings')
        self.size, self.clip_length, self.temporal_stride = tuple(size), clip_length, temporal_stride
        self.sequences, self.examples, self.manifest = [], [], []
        for category in categories:
            for video in splits['categories'][category][role]:
                seq = CDNetSequence(Path(root) / category / video)
                vi = len(self.sequences)
                self.sequences.append(seq)
                labelled = []
                for fid in seq.frame_ids:
                    target, valid = self.read_target(seq, fid)
                    if valid.any():
                        labelled.append((fid, int(valid.sum()), int(target[valid].sum())))
                if not labelled:
                    raise ValueError(f'No scorable frames: {category}/{video}')
                positions = (range(len(labelled)) if frames == 0 else
                             np.linspace(0, len(labelled)-1, min(frames, len(labelled)), dtype=int))
                for position in positions:
                    fid, pixels, foreground = labelled[position]
                    self.examples.append((vi, fid))
                    self.manifest.append(dict(role=role, category=category, video=video,
                        frame_id=fid, valid_pixels=pixels, foreground_pixels=foreground))
                print(f'{role} {category}/{video}: {len(list(positions))} selected / '
                      f'{len(labelled)} labelled / {len(seq)} eligible', flush=True)

    @staticmethod
    def read_target(sequence, frame_id):
        path = sequence.targets.get(frame_id)
        if path is None:
            raise FileNotFoundError(f'Missing ground truth: {sequence.path}/{frame_id}')
        with Image.open(path) as image:
            labels = np.asarray(image.convert('L'))
        if labels.shape != sequence.roi.shape:
            raise ValueError(f'Annotation dimensions differ: {path}')
        valid = sequence.roi & np.isin(labels, [0, 50, 255])
        return labels == 255, valid

    def __len__(self):
        return len(self.examples)

    @lru_cache(maxsize=256)
    def rgb(self, sequence_index, frame_id):
        # Small per-worker cache of resized uint8 RGB only; no labels enter clips.
        with Image.open(self.sequences[sequence_index].inputs[frame_id]) as image:
            return np.asarray(image.convert('RGB').resize(
                self.size[::-1], Image.Resampling.BILINEAR)).copy()

    def clip_for(self, sequence_index, frame_id):
        seq = self.sequences[sequence_index]
        ids = history_ids(seq, frame_id, self.clip_length, self.temporal_stride)
        rgb = np.stack([self.rgb(sequence_index, fid) for fid in ids])
        return torch.from_numpy(rgb.transpose(3, 0, 1, 2).copy()).float().div_(255.)

    def native_target(self, index):
        vi, fid = self.examples[index]
        return self.read_target(self.sequences[vi], fid)

    def __getitem__(self, index):
        vi, fid = self.examples[index]
        target, valid = self.native_target(index)
        def resized(mask):
            array = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(
                self.size[::-1], Image.Resampling.NEAREST)).copy()
            return torch.from_numpy(array)[None].float()
        return self.clip_for(vi, fid), resized(target), resized(valid), index
