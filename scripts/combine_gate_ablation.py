#!/usr/bin/env python3
"""Combine the gate-ablation runs (tagesschau / NBC x seeded / seedless).

Each run directory holds per-video ``metrics_<variant>.json`` files. This script
prints one block per run -- the Table 1 metrics for every fusion variant, plus
the paired gate test (multimodal vs. no_gate) -- and writes a single LaTeX table
covering all runs.

Example:
    python3 scripts/combine_gate_ablation.py --latex data/gate_ablation_combined.tex
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))

from aggregate_gate_ablation import HEADLINE, SOURCES, collect, decimals_for, plain  # noqa: E402

# run label -> output directory (relative to the repo root)
RUNS = {
    "Tagesschau (seeded, openCLIP)": "data/output_gate_ablation_clip",
    "Tagesschau (seedless, openCLIP)": "data/output_gate_ablation_clip_noseed",
    "NBC (seeded, openCLIP)": "data/output_gate_ablation_nbc_clip",
    "NBC (seedless, openCLIP)": "data/output_gate_ablation_nbc_clip_noseed",
    "Tagesschau (seeded, SigLIP)": "data/output_gate_ablation_siglip",
    "Tagesschau (seedless, SigLIP)": "data/output_gate_ablation_siglip_noseed",
    "NBC (seeded, SigLIP)": "data/output_gate_ablation_nbc_siglip",
    "NBC (seedless, SigLIP)": "data/output_gate_ablation_nbc_siglip_noseed",
}

# Direction of improvement per metric: +1 higher is better, -1 lower is better.
DIRECTION = {
    "noise_ratio": -1,
    "topic_transition_rate": -1,
    "topic_entropy_normalized": +1,
    "topic_size_gini": -1,
    "num_topics_excluding_noise": +1,
    "topic_coherence_npmi": +1,
    "topic_word_metrics.topic_diversity": +1,
}


def run_stats(collected: dict[str, dict[str, dict[str, float]]], key: str, variant: str) -> float | None:
    values = [row[key] for row in collected[variant].values() if key in row]
    return float(np.mean(values)) if values else None


def gate_test(collected: dict[str, dict[str, dict[str, float]]], key: str) -> dict[str, float | None] | None:
    stems = sorted(set(collected["multimodal"]) & set(collected["no_gate"]))
    pairs = [
        (collected["multimodal"][s][key], collected["no_gate"][s][key])
        for s in stems
        if key in collected["multimodal"].get(s, {}) and key in collected["no_gate"].get(s, {})
    ]
    if not pairs:
        return None
    gated, ungated = (np.asarray(v, dtype=float) for v in zip(*pairs))
    delta = gated - ungated
    improved = int(np.sum(delta * DIRECTION.get(key, 1) > 0))
    try:
        _, p_value = wilcoxon(gated, ungated)
    except ValueError:
        p_value = None
    return {
        "mean_delta": float(np.mean(delta)),
        "median_delta": float(np.median(delta)),
        "n": int(delta.size),
        "gate_better": improved,
        "p_value": None if p_value is None else float(p_value),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latex", default=str(ROOT / "data" / "gate_ablation_combined.tex"))
    parser.add_argument("--json", default=str(ROOT / "data" / "gate_ablation_combined.json"))
    args = parser.parse_args()

    combined: dict[str, dict] = {}
    latex_blocks: list[str] = []

    for label, rel_dir in RUNS.items():
        out_dir = ROOT / rel_dir
        if not out_dir.exists():
            print(f"[skip] {label}: {out_dir} not found")
            continue
        collected = collect(out_dir)
        variants = [v for v in SOURCES if collected[v]]
        if "no_gate" not in variants:
            print(f"[skip] {label}: no no_gate metrics")
            continue

        counts = {v: len(collected[v]) for v in variants}
        print(f"\n=== {label} — {rel_dir} — videos: {counts} ===")

        label_width = max(len(plain(HEADLINE[k][0])) for k in HEADLINE) + 2
        cell_width = max(len(SOURCES[v]) for v in variants) + 2
        header = (
            "Metric".ljust(label_width)
            + "".join(SOURCES[v].rjust(cell_width) for v in variants)
            + "gate delta".rjust(14)
            + "better".rjust(10)
            + "p".rjust(12)
        )
        print(header)
        print("-" * len(header))

        run_entry: dict[str, dict] = {"dir": rel_dir, "video_counts": counts, "metrics": {}}
        for key, (latex_label, digits) in HEADLINE.items():
            means = {v: run_stats(collected, key, v) for v in variants}
            if all(m is None for m in means.values()):
                continue
            test = gate_test(collected, key)
            cells = "".join(
                (f"{means[v]:.{digits}f}" if means[v] is not None else "n/a").rjust(cell_width)
                for v in variants
            )
            if test:
                extra = (
                    f"{test['mean_delta']:+.{digits}f}".rjust(14)
                    + f"{test['gate_better']}/{test['n']}".rjust(10)
                    + ("n/a" if test["p_value"] is None else f"{test['p_value']:.3f}").rjust(12)
                )
            else:
                extra = "".rjust(36)
            print(plain(latex_label).ljust(label_width) + cells + extra)
            run_entry["metrics"][key] = {"mean": means, "gate_test": test}

        combined[label] = run_entry

        # LaTeX block: one \multicolumn row per dataset/config, then its metrics.
        block = [rf"\multicolumn{{{len(variants) + 1}}}{{l}}{{\textbf{{{label}}} ($n={max(counts.values())}$)}} \\"]
        for key, (latex_label, digits) in HEADLINE.items():
            means = {v: run_stats(collected, key, v) for v in variants}
            if all(m is None for m in means.values()):
                continue
            cells = " & ".join(
                f"{means[v]:.{digits}f}" if means[v] is not None else "--" for v in variants
            )
            block.append(rf"\quad {latex_label} & {cells} \\")
        latex_blocks.append("\n".join(block))

    if not combined:
        print("No runs found.")
        return 1

    any_run = next(iter(combined.values()))
    variants = [v for v in SOURCES if v in next(iter(any_run["metrics"].values()))["mean"]]
    latex = "\n".join(
        [
            r"\begin{tabular}{l" + "c" * len(variants) + "}",
            r"\toprule",
            r"\textbf{Metric} & " + " & ".join(rf"\textbf{{{SOURCES[v]}}}" for v in variants) + r" \\ \midrule",
            "\n\\midrule\n".join(latex_blocks),
            r"\bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    Path(args.latex).write_text(latex, encoding="utf-8")
    Path(args.json).write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\nWrote {args.latex}\nWrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
