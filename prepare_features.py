"""Prepare shared training/validation feature caches from fixed video splits."""

import json
import hashlib
import argparse
from pathlib import Path

import numpy as np

from dataloader import CDNetSequence
from project_utils import LABEL_POLICY, chosen_frames, fingerprint, load_splits
from temporal_features import HISTORY_LAGS, TEMPORAL_FEATURE_NAMES, features_for_frame

ROOT = Path(__file__).resolve().parent

def feature_source_id():
    source = b"".join((ROOT / name).read_bytes() for name in
                      ["dataloader.py", "features.py", "temporal_features.py"])
    
    return hashlib.sha256(source).hexdigest()[:16]


def collect(root, category, videos, frames, rng, pixel_fraction=None, validation_pixels=5000):
    xs, ys, origins, records = [], [], [], []
    for video_index, video in enumerate(videos):
        sequence = CDNetSequence(root / category / video)
        ids = chosen_frames(sequence, frames)
        for index, frame_id in enumerate(ids, 1):
            sample = sequence.load_frame(frame_id)
            labels, valid = sample["mask"].ravel(), sample["valid"].ravel()
            candidates = np.flatnonzero(valid)
            if pixel_fraction is None:
                chosen = rng.choice(candidates, min(validation_pixels, len(candidates)), replace=False)
            else:
                # Uniform sampling preserves the class mix approximately, without class caps.
                count = max(1, int(len(candidates) * pixel_fraction)) if len(candidates) else 0
                chosen = rng.choice(candidates, count, replace=False)
            records.append({"video": video, "frame_id": frame_id,
                            "valid_pixels": int(valid.sum()), "sampled_pixels": len(chosen),
                            "foreground_samples": int(labels[chosen].sum()), "roi_policy": sequence.roi_policy})
            if len(chosen):
                full_features = features_for_frame(sequence, sample)
                xs.append(full_features.reshape(-1, len(TEMPORAL_FEATURE_NAMES))[chosen])
                ys.append(labels[chosen])
                
                # Columns: video index in the role list, frame number, flattened pixel index.
                origins.append(np.column_stack([np.full(len(chosen), video_index),
                                                 np.full(len(chosen), frame_id), chosen]).astype(np.int32))
            if index % 50 == 0 or index == len(ids):
                print(f"{category}/{video}: {index}/{len(ids)} selected frames", flush=True)
    if not xs:
        raise ValueError(f"No valid examples for {category}: {videos}")
    X, y = np.concatenate(xs), np.concatenate(ys)
    if len(np.unique(y)) != 2:
        raise ValueError(f"Both classes are needed for {category}: increase frame sampling")

    return X, y, np.concatenate(origins), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "dataset2014/dataset")
    parser.add_argument("--splits", type=Path, default=ROOT / "splits.json")
    parser.add_argument("--categories", nargs="+", help="Default: every category in splits.json")
    parser.add_argument("--output-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--train-frames", type=int, default=200, help="Per training video; 0 = all eligible frames")
    parser.add_argument("--validation-frames", type=int, default=100, help="Per validation video; 0 = all eligible frames")
    parser.add_argument("--train-pixel-fraction", type=float, default=0.20,
                        help="Fraction of valid ROI pixels sampled per training frame (default: 0.20)")
    parser.add_argument("--validation-pixels", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.train_frames, args.validation_frames) < 0 or args.validation_pixels < 1:
        parser.error("Frame counts must be nonnegative and validation pixel cap positive")
    if not 0 < args.train_pixel_fraction <= 1:
        parser.error("train-pixel-fraction must be greater than 0 and at most 1")
    config = load_splits(args.splits)
    categories = args.categories or list(config["categories"])
    if len(set(categories)) != len(categories) or any(c not in config["categories"] for c in categories):
        parser.error("Use distinct category names from splits.json")
    root = args.data_root.resolve()
    # Check assigned paths, without reading test labels.
    for category in categories:
        for videos in config["categories"][category].values():
            for video in videos:
                if not (root / category / video / "input").is_dir():
                    parser.error(f"Missing video: {category}/{video}")
        if any((args.output_dir / f"{category}.{suffix}").exists() for suffix in ["npz", "json"]):
            parser.error(f"Cache exists for {category}; reuse it or choose a new output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for category in categories:
        split = config["categories"][category]
        # Reset per category so selecting a subset does not change the samples.
        rng = np.random.default_rng(args.seed)
        X, y, train_origins, training = collect(root, category, split["train"], args.train_frames, rng,
                                               pixel_fraction=args.train_pixel_fraction)
        V, v, validation_origins, validation = collect(root, category, split["validation"],
            args.validation_frames, rng, validation_pixels=args.validation_pixels)
        path = args.output_dir / f"{category}.npz"
        np.savez_compressed(path, X_train=X, y_train=y, X_validation=V, y_validation=v,
                            train_origins=train_origins, validation_origins=validation_origins,
                            feature_names=np.array(TEMPORAL_FEATURE_NAMES))
        metadata = {"protocol": config["protocol"], "category": category, "split": split,
                    "split_id": fingerprint(split), "data_root": str(root), "seed": args.seed,
                    "feature_names": TEMPORAL_FEATURE_NAMES, "feature_source_id": feature_source_id(),
                    "history_lags": HISTORY_LAGS, "fixed_initialization_window": False,
                    "label_policy": LABEL_POLICY, "train_frames_per_video": args.train_frames,
                    "validation_frames_per_video": args.validation_frames,
                    "train_pixel_fraction": args.train_pixel_fraction,
                    "training_sampling": "Uniform without replacement from valid ROI pixels per frame; floor(fraction * valid_pixels), minimum 1 for nonempty frames; no class balancing",
                    "validation_pixels_per_frame": args.validation_pixels,
                    "training_frames": training, "validation_frames": validation,
                    "training_counts": {"background": int((y == 0).sum()), "foreground": int((y == 1).sum())},
                    "validation_counts": {"background": int((v == 0).sum()), "foreground": int((v == 1).sum())},
                    "cache_id": hashlib.sha256(path.read_bytes()).hexdigest()[:16]}
        (args.output_dir / f"{category}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        
        print(f"Saved {category}: train={X.shape}, validation={V.shape}", flush=True)


if __name__ == "__main__":
    main()
