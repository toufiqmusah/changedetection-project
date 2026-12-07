"""
Example:
    sequence = CDNetSequence("dataset2014/dataset/baseline/highway")
    for sample in sequence.iter_frames(step=50):
        image, previous = sample["image"], sample["previous"]
        mask, valid = sample["mask"], sample["valid"]
"""

import numpy as np
from PIL import Image
from pathlib import Path
import warnings


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


class CDNetSequence:
    """
    Load one video lazily, without background estimation or a warm-up window.
    """

    def __init__(self, sequence_dir):
        self.path = Path(sequence_dir)
        inputs = sorted((self.path / "input").glob("in*.jpg"))
        if not inputs:
            raise FileNotFoundError(f"No input frames in {self.path / 'input'}")
        self.inputs = {int(p.stem[2:]): p for p in inputs}
        self.targets = {
            int(p.stem[2:]): p
            for p in sorted((self.path / "groundtruth").glob("gt*"))
            if p.suffix.lower() in {".png", ".bmp"}
        }
        start, end = map(int, (self.path / "temporalROI.txt").read_text().split())
        self.frame_ids = [i for i in self.inputs if start <= i <= end and i - 1 in self.inputs]
        if not self.frame_ids:
            raise ValueError("No scoring frames with a preceding frame")

        with Image.open(self.path / "ROI.bmp") as roi:
            self.roi = np.asarray(roi.convert("L")) > 0
        self.roi_policy = "ROI.bmp plus per-frame labels"
        shape = load_rgb(inputs[0]).shape[:2]
        if shape != self.roi.shape:
            # In this copy of CDnet, cameraJitter/traffic has a 352-wide ROI
            # bitmap but 320-wide frames/masks. Label 85 directly encodes
            # Non-ROI pixels; use those annotations rather than resizing a mask
            # whose spatial alignment cannot be established.
            self.roi_policy = "per-frame labels only (ROI.bmp size mismatch)"
            warnings.warn(f"{self.path}: ROI.bmp {self.roi.shape} != frames {shape}; "
                          "using per-frame Non-ROI labels for spatial exclusion.", stacklevel=2)
            self.roi = np.ones(shape, dtype=bool)

    def __len__(self):
        return len(self.frame_ids)

    def load_frame(self, frame_id):
        """Return one labelled sample; annotations are never input features."""
        if frame_id not in self.frame_ids:
            raise ValueError(f"Frame {frame_id} is outside the eligible scoring interval")
        if frame_id not in self.targets:
            raise FileNotFoundError(f"Missing ground truth for frame {frame_id}")
        image = load_rgb(self.inputs[frame_id])
        previous = load_rgb(self.inputs[frame_id - 1])
        with Image.open(self.targets[frame_id]) as target:
            labels = np.asarray(target.convert("L"))
        if image.shape != previous.shape or image.shape[:2] != self.roi.shape:
            raise ValueError(f"Input dimensions differ at frame {frame_id}")
        if labels.shape != self.roi.shape:
            raise ValueError(f"Mask dimensions differ at frame {frame_id}")
        # 50 (shadow) is background; 85 and 170 are ignored.
        valid = self.roi & np.isin(labels, [0, 50, 255])
        return {
            "frame_id": frame_id,
            "image": image,
            "previous": previous,
            "mask": (labels == 255).astype(np.uint8),
            "valid": valid,
        }

    def iter_frames(self, step=1):
        """Yield labelled frames in order; step skips frames, never pixels.

        previous is always the immediately preceding video frame, even when
        step > 1. Invalid pixels must be excluded using valid.
        No frames or labels from the future are used to construct the inputs.
        """
        if step < 1:
            raise ValueError("step must be a positive integer")
        for frame_id in self.frame_ids[::step]:
            yield self.load_frame(frame_id)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sequence", nargs="?",
        default=Path(__file__).parent.parent / "dataset2014/dataset/baseline/highway",
    )
    args = parser.parse_args()
    sequence = CDNetSequence(args.sequence)
    sample = next(sequence.iter_frames())
    print(f"Sequence: {sequence.path.name}; available scoring frames: {len(sequence)}")
    print(f"First scoring frame: {sample['frame_id']}")
    print(f"Valid pixels: {sample['valid'].sum()}; foreground: {sample['mask'][sample['valid']].sum()}")
