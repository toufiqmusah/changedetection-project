"""Worked sklearn trainer: copy this file for a colleague's alternative model.

Change MODEL_NAME, make_model(), PARAM_GRID and THRESHOLDS. Keep shared
sampling, validation selection and test evaluation unchanged for comparisons.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import train_test_split

from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDClassifier

from prepare_features import feature_source_id
from project_utils import (FEATURE_SETS, confusion_counts, evaluate_test, fingerprint,
                           load_splits, metrics, model_scores, save_figures, write_csv)

MODEL_NAME = "rbf_svm_2"
PARAM_GRID = {"classifier__C": [0.1, 1.0]}
THRESHOLDS = [-1.0, -0.5, 0.0, 0.5, 1.0]

def make_model():
    return Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    ))
])

def batched_model_scores(model, X, batch_size=20000):
    scores = np.empty(X.shape[0])

    for start in range(0, X.shape[0], batch_size):
        end = min(start + batch_size, X.shape[0])
        scores[start:end] = model.decision_function(X[start:end])

    return scores

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", required=True)
    parser.add_argument("--features", choices=FEATURE_SETS, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--splits", type=Path, default=Path(__file__).parent / "splits.json")
    parser.add_argument("--data-root", type=Path, help="Override the cached dataset path")
    parser.add_argument("--output", type=Path, help="Default: results/MODEL_NAME/category/features")
    parser.add_argument("--test-frames", type=int, default=100, help="Per test video; 0 = all eligible frames")
    parser.add_argument("--no-video", action="store_true", help="Skip the qualitative 15-second demo export")
    parser.add_argument("--video-fps", type=int, default=10, help="Demo playback FPS; not source recording FPS")
    args = parser.parse_args()
    
    if args.test_frames < 0:
        parser.error("test-frames must be nonnegative")
    if args.video_fps < 1:
        parser.error("video-fps must be positive")
    config = load_splits(args.splits)
    if args.category not in config["categories"]:
        parser.error("Choose a category from splits.json")
    metadata = json.loads((args.cache_dir / f"{args.category}.json").read_text())
    split = config["categories"][args.category]
    if metadata["protocol"] != config["protocol"] or metadata["split"] != split:
        parser.error("Cache does not match the current fixed split; prepare a new cache")
    if metadata["feature_source_id"] != feature_source_id():
        parser.error("Feature extraction source changed; prepare a new cache")
    path = args.cache_dir / f"{args.category}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest()[:16] != metadata["cache_id"]:
        parser.error("Feature cache checksum differs from metadata")
    n_features = len(FEATURE_SETS[args.features])
    
    with np.load(path, allow_pickle=False) as data:
        if data["feature_names"].tolist() != FEATURE_SETS["temporal"]:
            parser.error("Unexpected feature columns in cache")
        X, y = data["X_train"][:, :n_features], data["y_train"]
        V, v = data["X_validation"][:, :n_features], data["y_validation"]

        # need to use subset for rbf due to complexity being squared
        train_indices, _ = train_test_split(
            np.arange(len(y)),
            train_size=10000,
            stratify=y,
            random_state=42
        )

        X_subset = X[train_indices]
        y_subset = y[train_indices]


        val_indices, _ = train_test_split(
            np.arange(len(v)),
            train_size=10000,
            stratify=v,
            random_state=42
        )

        V_subset = V[val_indices]
        v_subset = v[val_indices]


    output = args.output or Path("results") / MODEL_NAME / args.category / args.features
    
    if output.exists():
        parser.error("Output already exists; choose a fresh --output directory")
    output.mkdir(parents=True)
    search, best_model, best_row = [], None, None

    print("Starting training")
    for params in ParameterGrid(PARAM_GRID):

        print("X size: ", X.shape[0])
        
        model = make_model().set_params(**params)
        print("model created")
        start = perf_counter()
        model.fit(X_subset, y_subset)
        print("model fitted")
        fit_seconds = perf_counter() - start
        score = model_scores(model, V_subset)
        for threshold in THRESHOLDS:
            row = {"params": json.dumps(params, sort_keys=True), "threshold": threshold,
                   "fit_seconds": fit_seconds, **metrics(confusion_counts(v_subset, score >= threshold))}
            search.append(row)
            if best_row is None or row["f1"] > best_row["f1"]:
                best_model, best_row = model, row
        print(f"{MODEL_NAME} {args.category}/{args.features} {params}: best validation F1={best_row['f1']:.4f}", flush=True)
    write_csv(output / "validation_search.csv", search)
   
    # Freeze model and threshold BEFORE evaluating held-out test videos.
    

    run_config = {"protocol": config["protocol"], "category": args.category, "split": split,
                  "split_id": metadata["split_id"], "cache_id": metadata["cache_id"],
                  "feature_source_id": metadata["feature_source_id"], "model_name": MODEL_NAME,
                  "feature_set": args.features, "feature_names": FEATURE_SETS[args.features],
                  "selected_params": json.loads(best_row["params"]), "threshold": best_row["threshold"],
                  "validation_f1": best_row["f1"], "test_frames_requested": args.test_frames,
                  "sklearn_version": sklearn.__version__, "training_metadata": metadata}
    (output / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")

    print("begin joblib.dump")

    joblib.dump({"model": best_model, "threshold": best_row["threshold"],
                 "feature_set": args.features, "feature_names": FEATURE_SETS[args.features]}, output / "model.joblib")
    root = args.data_root or Path(metadata["data_root"])

    print("begin joblib.dump completed")

    print("begin test evalution")

    svc = best_model.named_steps["classifier"]

    print("Training samples:", len(X_subset))
    print("Support vectors:", len(svc.support_))
    print("Support vectors per class:", svc.n_support_)
    print("Validation samples:", len(V_subset))

    test_rows, frame_rows, coverage = evaluate_test(best_model, best_row["threshold"], root,
        args.category, split["test"], args.features, args.test_frames, output)

    print("test evalution complete")
    
    write_csv(output / "test_per_video.csv", test_rows)
    write_csv(output / "test_per_frame.csv", frame_rows)

    total = sum((np.array([r[k] for k in ["tp", "fp", "fn", "tn"]]) for r in test_rows), start=np.zeros(4, dtype=np.int64))
    average = {key: float(np.mean([r[key] for r in test_rows])) for key in ["precision", "recall", "f1", "iou", "fpr"]}
    summary = {"protocol": config["protocol"], "category": args.category, "model": MODEL_NAME,
               "features": args.features, "cache_id": metadata["cache_id"], "split_id": metadata["split_id"],
               "coverage_id": fingerprint(coverage), "evaluation": "full" if args.test_frames == 0 else "sampled",
               "training_pixels": len(y), "validation_pixels": len(v),
               "selected_test_frames": sum(r["selected_frames"] for r in test_rows),
               "labelled_test_frames": sum(r["labelled_frames"] for r in test_rows),
               "validation_f1": best_row["f1"], **average}
    write_csv(output / "summary.csv", [summary])
    result = {"summary": summary, "pixel_pooled": metrics(total), "per_video": test_rows,
              "test_frame_ids": coverage, "selected_validation": best_row,
              "evaluation_note": "Every valid pixel in selected test frames; no test balancing or fitting. Undefined ratios use zero."}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    save_figures(output, search, test_rows, frame_rows)

    print("Creating video...")
    if not args.no_video:
        from demo_video import export_run_videos
        export_run_videos(output, data_root=root, fps=args.video_fps)

    print("Video creation complete")
    print(f"Saved {output}; test F1={summary['f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
