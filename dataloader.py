"""
Example:
    sequence = CDNetSequence("dataset2014/dataset/baseline/highway")
    background = sequence.background  # H x W x 3, float32 in [0, 1]
    for sample in sequence.iter_frames(step=50):
        image, previous = sample["image"], sample["previous"]
        mask, valid = sample["mask"], sample["valid"]
"""

import numpy as np
from PIL import Image
from pathlib import Path


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


class CDNetSequence:
    """
    Load one video lazily, with a median background from its opening frames.
    """

    def __init__(self, sequence_dir, background_frames=100):
        self.path = Path(sequence_dir)
        inputs = sorted((self.path / "input").glob("in*.jpg"))
        if not inputs:
            raise FileNotFoundError(f"No input frames in {self.path / 'input'}")
        if not 1 <= background_frames < len(inputs):
            raise ValueError("background_frames must be between 1 and frame count - 1")

        self.inputs = {int(p.stem[2:]): p for p in inputs}
        self.targets = {
            int(p.stem[2:]): p
            for p in sorted((self.path / "groundtruth").glob("gt*"))
            if p.suffix.lower() in {".png", ".bmp"}
        }
        start, end = map(int, (self.path / "temporalROI.txt").read_text().split())
        warmup_end = int(inputs[background_frames - 1].stem[2:])
        self.frame_ids = [i for i in self.inputs if max(start, warmup_end + 1) <= i <= end]
        if not self.frame_ids:
            raise ValueError("No scoring frames remain after background initialization")

        with Image.open(self.path / "ROI.bmp") as roi:
            self.roi = np.asarray(roi.convert("L")) > 0
        self.background = np.median(
            np.stack([load_rgb(p) for p in inputs[:background_frames]]), axis=0
        ).astype(np.float32)
        if self.background.shape[:2] != self.roi.shape:
            raise ValueError("Spatial ROI and input frame dimensions differ")

    def __len__(self):
        return len(self.frame_ids)

    def iter_frames(self, step=1):
        """Yield labelled frames in order; step skips frames, never pixels.

        previous is always the immediately preceding video frame, even when
        step > 1. Invalid pixels have mask=0 but must be excluded using valid.
        No frames or labels from the future are used to construct the inputs.
        """
        if step < 1:
            raise ValueError("step must be a positive integer")
        for frame_id in self.frame_ids[::step]:
            if frame_id not in self.targets:
                raise FileNotFoundError(f"Missing ground truth for frame {frame_id}")
            if frame_id - 1 not in self.inputs:
                raise FileNotFoundError(f"Missing preceding frame for {frame_id}")
            image = load_rgb(self.inputs[frame_id])
            previous = load_rgb(self.inputs[frame_id - 1])
            with Image.open(self.targets[frame_id]) as target:
                labels = np.asarray(target.convert("L"))
            if image.shape != self.background.shape or previous.shape != image.shape:
                raise ValueError(f"Input dimensions differ at frame {frame_id}")
            if labels.shape != self.roi.shape:
                raise ValueError(f"Mask dimensions differ at frame {frame_id}")

            # CDnet: 0=background, 50=shadow, 85=outside ROI,
            # 170=unknown, 255=foreground. Shadows count as background.
            valid = self.roi & np.isin(labels, [0, 50, 255])
            yield {
                "frame_id": frame_id,
                "image": image,
                "previous": previous,
                "mask": (labels == 255).astype(np.uint8),
                "valid": valid,
            }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sequence", nargs="?",
        default=Path(__file__).parent / "dataset2014/dataset/baseline/highway",
    )
    parser.add_argument("--background-frames", type=int, default=100)
    args = parser.parse_args()
    sequence = CDNetSequence(args.sequence, args.background_frames)
    sample = next(sequence.iter_frames())
    print(f"Sequence: {sequence.path.name}; available scoring frames: {len(sequence)}")
    print(f"Background: {sequence.background.shape}, {sequence.background.dtype}")
    print(f"First scoring frame: {sample['frame_id']}")
    print(f"Valid pixels: {sample['valid'].sum()}; foreground: {sample['mask'][sample['valid']].sum()}")
