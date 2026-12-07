"""Combine Completed Runs into a Presentation Table and F1 Chart."""

import json
import argparse
from pathlib import Path

import numpy as np

from project_utils import plotting, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = []

    for path in sorted(args.results_dir.rglob("metrics.json")):
        record = json.loads(path.read_text())
        if "summary" in record:
            rows.append({**record["summary"], "run_path": str(path.parent)})
    
    if not rows:
        parser.error("No completed runs with the current summary format")
    seen, conditions = set(), {}
    
    for row in rows:
        key = (row["model"], row["category"], row["features"])
        if key in seen:
            parser.error(f"Duplicate model/category/features run: {key}; combine one experiment set at a time")
        seen.add(key)
        signature = (row["protocol"], row["cache_id"], row["split_id"], row["coverage_id"])
        if row["category"] in conditions and signature != conditions[row["category"]]:
            parser.error(f"Incompatible samples/splits/test coverage in {row['category']}; do not mix budgets")
        conditions[row["category"]] = signature

    args.results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.results_dir / "comparison.csv", rows)
    plt = plotting()

    categories = sorted(conditions)
    variants = sorted({(r["model"], r["features"]) for r in rows})
    fig, axis = plt.subplots(figsize=(max(9, len(categories)*1.7), 5), constrained_layout=True)
    positions, width = np.arange(len(categories)), 0.8 / len(variants)
    
    for index, (model, features) in enumerate(variants):
        values = [next((r["f1"] for r in rows if
                       (r["category"], r["model"], r["features"]) == (cat, model, features)), np.nan)
                  for cat in categories]
        bars = axis.bar(positions - 0.4 + width*(index+0.5), values, width,
                        label=f"{model} / {features}")
        if len(variants) <= 4:
            axis.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    coverage_label = "Full-video evaluation" if all(r["evaluation"] == "full" for r in rows) else "Pilot sampled-frame evaluation"
    axis.set(xticks=positions, xticklabels=categories, ylim=(0, 1.08), ylabel="Test foreground F1",
             title=f"Within-condition scene transfer\n{coverage_label}")
    axis.legend(fontsize=8, ncols=min(3, len(variants)))
    fig.savefig(args.results_dir / "comparison_f1.png", dpi=180)
    fig.savefig(args.results_dir / "comparison_f1.pdf")
    plt.close(fig)
    
    print(f"Combined {len(rows)} runs into {args.results_dir / 'comparison.csv'}")


if __name__ == "__main__":
    main()
