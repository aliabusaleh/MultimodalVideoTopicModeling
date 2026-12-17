#!/usr/bin/env python3
"""Aggregate the gate ablation over *every* metric the pipeline records.

Reads the per-video ``metrics_<variant>.json`` files and reports, per fusion
variant, the mean (and std) of every numeric metric: topic structure, topic
word metrics, coherence, and the per-embedding-space cluster metrics
(Silhouette / CH / DB / IEC / WE).

For the pair that isolates the gate (``multimodal`` vs. ``no_gate``, identical
representations except that the ablation fixes $s_i = 1$) it also reports the
paired per-video difference and a Wilcoxon signed-rank test for every metric.

Example:
    python3 scripts/aggregate_gate_ablation.py \
        --output-dir data/output_gate_ablation \
        --latex data/output_gate_ablation/table1_gate_ablation.tex
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).parent.parent

# variant name -> column header
SOURCES = {
    "text": "Text-Based",
    "concat_text_audio_visual": "Concat (no gate, no inter.)",
    "no_gate": "Concat+Interactions (no gate)",
    "multimodal": "Multimodal (gated)",
}

# The Table 1 subset: key -> (LaTeX label, decimals)
HEADLINE = {
    "noise_ratio": (r"Noise Ratio $\downarrow$", 4),
    "topic_transition_rate": (r"Topic Transition Rate $\downarrow$", 4),
    "topic_entropy_normalized": (r"Topic Entropy (Normalized) $\uparrow$", 4),
    "topic_size_gini": (r"Topic Size Gini $\downarrow$", 4),
    "num_topics_excluding_noise": (r"Num Topics (Excl. Noise) $\uparrow$", 2),
    "topic_coherence_npmi": (r"Topic Coherence (NPMI) $\uparrow$", 4),
    "topic_word_metrics.topic_diversity": (r"Topic Diversity $\uparrow$", 4),
}

# Metrics that describe the input, not the model: reported but never compared.
DESCRIPTIVE = {
    "num_segments",
    "total_duration_s",
    "avg_segment_duration_s",
    "avg_tokens_per_segment",
    "vocabulary_size",
}


def flatten(payload: Any, prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            flat.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(payload, bool):
        pass
    elif isinstance(payload, (int, float)) and payload is not None:
        flat[prefix] = float(payload)
    return flat


def collect(output_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Return {variant: {video_stem: {metric_key: value}}}."""
    collected: dict[str, dict[str, dict[str, float]]] = {src: {} for src in SOURCES}
    for variant in SOURCES:
        for path in sorted(output_dir.glob(f"*/metrics_{variant}.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            collected[variant][path.parent.name] = flatten(payload.get("metrics", payload))
    return collected


def decimals_for(key: str) -> int:
    if key in HEADLINE:
        return HEADLINE[key][1]
    if key.endswith(("num_segments", "vocabulary_size")):
        return 1
    if key.endswith(("total_duration_s", "calinski_harabasz", "num_topics_excluding_noise")):
        return 2
    return 4


def paired_values(
    collected: dict[str, dict[str, dict[str, float]]],
    key: str,
    left: str,
    right: str,
) -> tuple[np.ndarray, np.ndarray]:
    stems = sorted(set(collected[left]) & set(collected[right]))
    pairs = [
        (collected[left][s][key], collected[right][s][key])
        for s in stems
        if key in collected[left][s] and key in collected[right][s]
    ]
    if not pairs:
        return np.array([]), np.array([])
    left_values, right_values = zip(*pairs)
    return np.asarray(left_values, dtype=float), np.asarray(right_values, dtype=float)


def plain(label: str) -> str:
    return (
        label.replace("$", "")
        .replace(r"\downarrow", "v")
        .replace(r"\uparrow", "^")
        .replace("\\", "")
        .strip()
    )


def print_table(
    title: str,
    keys: list[str],
    variants: list[str],
    means: dict[str, dict[str, float]],
    stds: dict[str, dict[str, float]],
    show_std: bool,
) -> None:
    label_width = max([len(plain(HEADLINE.get(k, (k, 0))[0])) for k in keys] + [20]) + 2
    cell_width = max(len(SOURCES[v]) for v in variants) + 2
    print(f"\n{title}")
    header = "Metric".ljust(label_width) + "".join(SOURCES[v].rjust(cell_width) for v in variants)
    print(header)
    print("-" * len(header))
    for key in keys:
        label = plain(HEADLINE[key][0]) if key in HEADLINE else key
        digits = decimals_for(key)
        cells = []
        for variant in variants:
            if key not in means[variant]:
                cells.append("n/a".rjust(cell_width))
                continue
            text = f"{means[variant][key]:.{digits}f}"
            if show_std and key in stds[variant]:
                text += f" ±{stds[variant][key]:.{digits}f}"
            cells.append(text.rjust(cell_width))
        print(label.ljust(label_width) + "".join(cells))


def latex_table(keys: list[str], variants: list[str], means: dict[str, dict[str, float]]) -> str:
    lines = [
        r"\begin{tabular}{l" + "c" * len(variants) + "}",
        r"\toprule",
        r"\textbf{Metric} & "
        + " & ".join(rf"\textbf{{{SOURCES[v]}}}" for v in variants)
        + r" \\ \midrule",
    ]
    for key in keys:
        label = HEADLINE[key][0] if key in HEADLINE else key.replace("_", r"\_")
        digits = decimals_for(key)
        cells = [
            f"{means[v][key]:.{digits}f}" if key in means[v] else "--" for v in variants
        ]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data" / "output_gate_ablation"),
        help="Pipeline output root holding the per-video metric files",
    )
    parser.add_argument(
        "--latex",
        default=None,
        help="Path for the Table 1 LaTeX body (a *_full.tex with every metric is written next to it)",
    )
    parser.add_argument(
        "--json",
        default=None,
        help="Optional path for the full aggregate (means, stds, paired gate tests) as JSON",
    )
    parser.add_argument("--std", action="store_true", help="Also show the per-video std in the tables")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    collected = collect(output_dir)

    variants = [v for v in SOURCES if collected[v]]
    if "no_gate" not in variants:
        print(
            f"No 'no_gate' metrics found under {output_dir}. "
            "Run the gate ablation first (scripts/slurm/gate_ablation.sbatch)."
        )
        return 1

    print(f"Source: {output_dir}")
    print(f"Videos per variant: { {v: len(collected[v]) for v in variants} }")

    all_keys = sorted({k for v in variants for row in collected[v].values() for k in row})
    headline_keys = [k for k in HEADLINE if any(k in row for v in variants for row in collected[v].values())]
    other_keys = [k for k in all_keys if k not in headline_keys and k not in DESCRIPTIVE]
    descriptive_keys = [k for k in all_keys if k in DESCRIPTIVE]

    means: dict[str, dict[str, float]] = {v: {} for v in variants}
    stds: dict[str, dict[str, float]] = {v: {} for v in variants}
    for variant in variants:
        for key in all_keys:
            values = [row[key] for row in collected[variant].values() if key in row]
            if not values:
                continue
            means[variant][key] = float(np.mean(values))
            stds[variant][key] = float(np.std(values))

    print_table("== Table 1 metrics ==", headline_keys, variants, means, stds, args.std)
    print_table("== All remaining metrics ==", other_keys, variants, means, stds, args.std)
    print_table("== Dataset descriptors (identical inputs) ==", descriptive_keys, variants, means, stds, args.std)

    # Gate contribution: gated vs. the identical representation with s_i = 1.
    gate_tests: dict[str, dict[str, float | None]] = {}
    if "multimodal" in variants:
        print("\n== Gate contribution (multimodal - no_gate), paired over videos ==")
        label_width = max(len(k) for k in all_keys) + 2
        print(
            "Metric".ljust(label_width)
            + "mean delta".rjust(14)
            + "median delta".rjust(14)
            + "n".rjust(6)
            + "wins".rjust(8)
            + "p (Wilcoxon)".rjust(16)
        )
        print("-" * (label_width + 58))
        for key in headline_keys + other_keys:
            gated, ungated = paired_values(collected, key, "multimodal", "no_gate")
            if gated.size == 0:
                continue
            delta = gated - ungated
            wins = int(np.sum(delta > 0))
            try:
                _, p_value = wilcoxon(gated, ungated)
                p_text = f"{p_value:.3e}"
            except ValueError:  # all differences are zero
                p_value = None
                p_text = "n/a"
            digits = decimals_for(key)
            print(
                key.ljust(label_width)
                + f"{np.mean(delta):+.{digits}f}".rjust(14)
                + f"{np.median(delta):+.{digits}f}".rjust(14)
                + str(delta.size).rjust(6)
                + f"{wins}/{delta.size}".rjust(8)
                + p_text.rjust(16)
            )
            gate_tests[key] = {
                "mean_delta": float(np.mean(delta)),
                "median_delta": float(np.median(delta)),
                "n": int(delta.size),
                "gate_better_count": wins,
                "p_value": None if p_value is None else float(p_value),
            }
        print(
            "\nNote: 'wins' counts videos where the gated value is higher; whether higher "
            "is better depends on the metric (noise ratio and transition rate are lower-is-better)."
        )

    if args.latex:
        latex_path = Path(args.latex)
        latex_path.parent.mkdir(parents=True, exist_ok=True)
        latex_path.write_text(latex_table(headline_keys, variants, means), encoding="utf-8")
        full_path = latex_path.with_name(latex_path.stem + "_full" + latex_path.suffix)
        full_path.write_text(latex_table(headline_keys + other_keys, variants, means), encoding="utf-8")
        print(f"\nWrote LaTeX tables to {latex_path} and {full_path}")

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(
                {
                    "output_dir": str(output_dir),
                    "video_counts": {v: len(collected[v]) for v in variants},
                    "mean": means,
                    "std": stds,
                    "gate_tests": gate_tests,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Wrote aggregate JSON to {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
