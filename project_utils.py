"""Shared Data/Eval Helpers"""

import os
import csv
import json
import hashlib
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from dataloader import CDNetSequence
from features import FEATURE_NAMES, extract_features, select_frames
from temporal_features import TEMPORAL_FEATURE_NAMES, features_for_frame

FEATURE_SETS = {"adjacent": FEATURE_NAMES, "temporal": TEMPORAL_FEATURE_NAMES}
LABEL_POLICY = {"background": [0, 50], "foreground": [255], "ignore": [85, 170]}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def load_splits(path):
    config = json.loads(Path(path).read_text())
    all_videos = []
    
    for category, split in config["categories"].items():
        if set(split) != {"train", "validation", "test"}:
            raise ValueError(f"Expected train/validation/test lists for {category}")
        videos = [f"{category}/{v}" for role in ["train", "validation", "test"] for v in split[role]]
        if not all(split.values()) or len(videos) != len(set(videos)):
            raise ValueError(f"Empty or overlapping video assignments in {category}")
        all_videos.extend(videos)
    if len(all_videos) != len(set(all_videos)):
        raise ValueError("Duplicate video assignments")

    return config


def chosen_frames(sequence, count):
    """Zero means every eligible frame; positive counts are evenly spaced."""
    if count < 0:
        raise ValueError("Frame count cannot be negative")

    return sequence.frame_ids if count == 0 else select_frames(sequence, count)


def frame_features(sequence, sample, feature_set):
    if feature_set == "adjacent":
        return extract_features(sample["image"], sample["previous"])
    if feature_set == "temporal":
        return features_for_frame(sequence, sample)
    raise ValueError(f"Unknown feature set: {feature_set}")


def confusion_counts(y, prediction):
    target, pred = np.asarray(y, dtype=bool), np.asarray(prediction, dtype=bool)
    
    return np.array([np.count_nonzero(target & pred), np.count_nonzero(~target & pred),
                     np.count_nonzero(target & ~pred), np.count_nonzero(~target & ~pred)], dtype=np.int64)


def metrics(counts):
    tp, fp, fn, tn = map(int, counts)
    divide = lambda a, b: a / b if b else 0.0
    
    return {"precision": divide(tp, tp + fp), "recall": divide(tp, tp + fn),
            "f1": divide(2 * tp, 2 * tp + fp + fn), "iou": divide(tp, tp + fp + fn),
            "fpr": divide(fp, fp + tn), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "valid_pixels": tp + fp + fn + tn, "foreground_pixels": tp + fn}


def model_scores(model, X):
    """Support sklearn margins (SVM) and binary probabilities (RF/MLP/kNN)."""
    if model.classes_.tolist() != [0, 1]:
        raise ValueError("Expected classes [0, 1]")
    if hasattr(model, "decision_function"):
        values = model.decision_function(X)
    elif hasattr(model, "predict_proba"):
        values = model.predict_proba(X)[:, 1]
    else:
        raise TypeError("Use a classifier with decision_function or predict_proba")
    if np.asarray(values).ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite binary decision scores")
    
    return np.asarray(values)


def write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty result table")
    
    with Path(path).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plotting():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cdnet-matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "cdnet-cache"))
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_example(path, sample, prediction, feature_maps):
    """Side-by-side panels with explicit invalid pixels and feature evidence."""
    plt = plotting()
    valid, target = sample["valid"], sample["mask"].astype(bool)
    pred = prediction.astype(bool)
    truth = np.where(valid, target, 0.5)
    output = np.where(valid, pred, 0.5)
    errors = np.full((*valid.shape, 3), 0.5)
    errors[valid] = 0
    errors[valid & pred & target] = [0, 0.75, 0]
    errors[valid & pred & ~target] = [1, 0, 0]
    errors[valid & ~pred & target] = [0, 0.4, 1]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    contents = [(sample["image"], "Current frame"), (truth, "Ground truth (grey = ignored)"),
                (output, "Prediction (grey = ignored)"), (errors, "TP green / FP red / FN blue"),
                (feature_maps[..., 3], "Adjacent-frame grayscale difference")]
    if feature_maps.shape[-1] > 6:
        contents.append((feature_maps[..., 9], "Normalized background deviation"))
    for axis, (data, title) in zip(axes.flat, contents):
        if data.ndim == 3:
            axis.imshow(data)
        else:
            limit = 1 if title.startswith(("Ground", "Prediction")) else max(float(np.quantile(data, 0.99)), 0.01)
            axis.imshow(data, cmap="gray", vmin=0, vmax=limit)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    for axis in list(axes.flat)[len(contents):]:
        axis.axis("off")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate_test(model, threshold, root, category, videos, feature_set, frame_count, output):
    """Score every valid pixel; no balancing, tuning or test-video fitting."""
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    video_rows, frame_rows, coverage = [], [], {}
    for video in videos:
        sequence = CDNetSequence(root / category / video)
        ids = chosen_frames(sequence, frame_count)
        coverage[video] = ids
        display_ids = {ids[i] for i in np.linspace(0, len(ids)-1, min(5, len(ids)), dtype=int)}
        total = np.zeros(4, dtype=np.int64)
        total_seconds, labelled = 0.0, 0
        for index, frame_id in enumerate(ids, 1):
            sample = sequence.load_frame(frame_id)
            valid = sample["valid"]
            if valid.any():
                labelled += 1
                start = perf_counter()
                features = frame_features(sequence, sample, feature_set)
                prediction = model_scores(model, features[valid]) >= threshold
                elapsed = perf_counter() - start
                counts = confusion_counts(sample["mask"][valid], prediction)
                if frame_id in display_ids:
                    full = np.zeros(valid.shape, dtype=np.uint8)
                    full[valid] = prediction
                    save_example(figures / f"example_{video}_{frame_id:06}.png", sample, full, features)
            else:
                counts, elapsed = np.zeros(4, dtype=np.int64), 0.0
            total += counts
            total_seconds += elapsed
            frame_rows.append({"video": video, "frame_id": frame_id, "seconds": elapsed, **metrics(counts)})
            if index % 100 == 0 or index == len(ids):
                print(f"Test {category}/{video}: {index}/{len(ids)} selected frames", flush=True)
        if not total.sum():
            raise ValueError(f"No valid test pixels in {category}/{video}")
        video_rows.append({"video": video, "category": category, "selected_frames": len(ids),
                           "labelled_frames": labelled, "eligible_frames": len(sequence),
                           "feature_and_predict_seconds": total_seconds, "roi_policy": sequence.roi_policy,
                           **metrics(total)})

    return video_rows, frame_rows, coverage


def save_figures(output, search_rows, test_rows, frame_rows):
    """Consistent figures for every colleague's model, not model-specific code."""
    
    plt = plotting()
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for params in sorted({r["params"] for r in search_rows}):
        rows = sorted((r for r in search_rows if r["params"] == params), key=lambda r: r["threshold"])
        axis.plot([r["threshold"] for r in rows], [r["f1"] for r in rows], marker="o", label=params)
    axis.set(xlabel="Decision threshold", ylabel="Validation foreground F1", ylim=(0, 1),
             title="Threshold selection on validation pixels")
    axis.legend(fontsize=8)
    fig.savefig(figures / "validation_thresholds.png", dpi=180)
    fig.savefig(figures / "validation_thresholds.pdf")
    plt.close(fig)

    total = sum((np.array([r[k] for k in ["tp", "fp", "fn", "tn"]]) for r in test_rows), start=np.zeros(4, dtype=np.int64))
    result = metrics(total)
    coverage_label = ("all eligible frames" if all(r["selected_frames"] == r["eligible_frames"] for r in test_rows)
                      else "sampled frames")

    matrix = np.array([[result["tn"], result["fp"]], [result["fn"], result["tp"]]])
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, axis = plt.subplots(figsize=(5, 4), constrained_layout=True)
    axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    
    for i in range(2):
        for j in range(2):
            axis.text(j, i, f"{matrix[i,j]:,}\n({normalized[i,j]:.1%})", ha="center", va="center",
                      color="white" if normalized[i,j] > 0.6 else "black")
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Background", "Foreground"],
             yticklabels=["Background", "Foreground"], xlabel="Predicted", ylabel="Actual",
             title=f"Test confusion matrix: {coverage_label}\nRow percentages")
    fig.savefig(figures / "confusion_matrix.png", dpi=180)
    fig.savefig(figures / "confusion_matrix.pdf")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    names = ["precision", "recall", "f1", "iou"]
    bars = axis.bar(names, [result[k] for k in names], color=["#4878A8", "#6ACC65", "#D65F5F", "#B47CC7"])
    axis.bar_label(bars, fmt="%.3f", padding=3)
    axis.set(ylim=(0, 1.08), ylabel="Score", title=f"Held-out test video: {coverage_label}")
    fig.savefig(figures / "test_metrics.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    for video in sorted({r["video"] for r in frame_rows}):
        rows = [r for r in frame_rows if r["video"] == video]
        axis.plot([r["frame_id"] for r in rows],
                  [r["f1"] if r["tp"] + r["fp"] + r["fn"] > 0 else np.nan for r in rows], label=video)
    axis.set(xlabel="Original frame number", ylabel="Foreground F1", ylim=(0, 1), title="Test performance over time")
    axis.legend(fontsize=8)
    fig.savefig(figures / "test_f1_over_time.png", dpi=180)
    plt.close(fig)
