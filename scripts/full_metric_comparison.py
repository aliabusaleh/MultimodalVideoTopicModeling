#!/usr/bin/env python3
"""Head-to-head comparison of the four fusion variants across every metric.

For each metric this script reports, per run:
    - the mean per variant
    - which variant wins (respecting the metric's direction)
    - per-video win rates for the three multimodal pairs
      (concat_text_audio_visual  vs  no_gate,
       no_gate                   vs  multimodal (gated),
       concat_text_audio_visual  vs  multimodal (gated))
    - paired Wilcoxon p-values on the same three pairs

Then it aggregates the "wins" across all runs so you can see, per metric, how
often each fusion mechanism actually comes out ahead across the eight runs
(tagesschau/NBC x seeded/seedless x openCLIP/SigLIP).

Usage:
    python scripts/full_metric_comparison.py --md data/full_metric_comparison.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from aggregate_gate_ablation import collect  # noqa: E402

RUNS = {
    "TS seeded  openCLIP":    "data/output_gate_ablation_clip",
    "TS seedless openCLIP":   "data/output_gate_ablation_clip_noseed",
    "NBC seeded  openCLIP":   "data/output_gate_ablation_nbc_clip",
    "NBC seedless openCLIP":  "data/output_gate_ablation_nbc_clip_noseed",
    "TS seeded  SigLIP":      "data/output_gate_ablation_siglip",
    "TS seedless SigLIP":     "data/output_gate_ablation_siglip_noseed",
    "NBC seeded  SigLIP":     "data/output_gate_ablation_nbc_siglip",
    "NBC seedless SigLIP":    "data/output_gate_ablation_nbc_siglip_noseed",
}

VARIANTS = ["text", "concat_text_audio_visual", "no_gate", "multimodal"]
SHORT = {
    "text": "text",
    "concat_text_audio_visual": "concat",
    "no_gate": "no-gate",
    "multimodal": "gate",
}

# Every metric we've seen from compute_numeric_metrics, with direction:
# +1 = higher is better, -1 = lower is better, 0 = descriptive (skip).
DIRECTION = {
    "num_topics_excluding_noise":                                        +1,
    "noise_segment_count":                                               -1,
    "noise_ratio":                                                       -1,
    "topic_entropy_normalized":                                          +1,
    "topic_size_gini":                                                   -1,
    "topic_transition_rate":                                             -1,
    "topic_coherence_npmi":                                              +1,
    "topic_word_metrics.topic_top_words_total":                          +1,
    "topic_word_metrics.topic_top_words_unique":                         +1,
    "topic_word_metrics.topic_diversity":                                +1,
    "num_segments":                                                       0,
    "total_duration_s":                                                   0,
    "avg_segment_duration_s":                                             0,
    "avg_tokens_per_segment":                                             0,
    "vocabulary_size":                                                    0,
}
# Per-embedding-space cluster metrics: same direction across all spaces.
for space in ("audio_embeddings", "visual_embeddings", "fused_embeddings",
              "multimodal_topic_embeddings", "multimodal_topic_embeddings_no_gate"):
    DIRECTION[f"embedding_cluster_metrics.{space}.silhouette_cosine"]  = +1
    DIRECTION[f"embedding_cluster_metrics.{space}.calinski_harabasz"]  = +1
    DIRECTION[f"embedding_cluster_metrics.{space}.davies_bouldin"]     = -1
    DIRECTION[f"embedding_cluster_metrics.{space}.iec_score"]          = +1
    DIRECTION[f"embedding_cluster_metrics.{space}.we_score"]           = +1

PAIRS = [
    ("concat_text_audio_visual", "no_gate"),   # does adding interactions help?
    ("no_gate", "multimodal"),                 # does the gate help on top of interactions?
    ("concat_text_audio_visual", "multimodal"),# does the whole mechanism help over naive concat?
]


def flatten(payload, prefix=""):
    flat = {}
    if isinstance(payload, dict):
        for k, v in payload.items():
            flat.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(payload, bool):
        pass
    elif isinstance(payload, (int, float)):
        flat[prefix] = float(payload)
    return flat


def collect_full(out_dir: Path):
    """Return {variant: {stem: {metric_key: value}}}."""
    data = {v: {} for v in VARIANTS}
    for variant in VARIANTS:
        for path in sorted(out_dir.glob(f"*/metrics_{variant}.json")):
            payload = json.loads(path.read_text())
            data[variant][path.parent.name] = flatten(payload.get("metrics", payload))
    return data


def paired(data, key, left, right):
    stems = sorted(set(data[left]) & set(data[right]))
    pairs = [(data[left][s][key], data[right][s][key])
             for s in stems
             if key in data[left].get(s, {}) and key in data[right].get(s, {})]
    if not pairs:
        return np.array([]), np.array([])
    lv, rv = zip(*pairs)
    return np.asarray(lv, dtype=float), np.asarray(rv, dtype=float)


def paired_test(data, key, left, right):
    lv, rv = paired(data, key, left, right)
    if lv.size == 0:
        return None
    delta = lv - rv
    direction = DIRECTION.get(key, 0)
    if direction != 0:
        left_wins = int(np.sum((lv - rv) * direction > 0))
        right_wins = int(np.sum((rv - lv) * direction > 0))
    else:
        left_wins = int(np.sum(lv > rv))
        right_wins = int(np.sum(rv > lv))
    ties = int(np.sum(lv == rv))
    try:
        _, p = wilcoxon(lv, rv)
    except ValueError:
        p = None
    return {
        "n": int(lv.size),
        "mean_delta": float(np.mean(delta)),
        "median_delta": float(np.median(delta)),
        "left_wins": left_wins,
        "right_wins": right_wins,
        "ties": ties,
        "p_value": None if p is None else float(p),
    }


def variant_means(data, key):
    means = {}
    for v in VARIANTS:
        vals = [row[key] for row in data[v].values() if key in row]
        means[v] = float(np.mean(vals)) if vals else None
    return means


def winner(means, key):
    """Best variant among the three multimodal ones (skipping text)."""
    direction = DIRECTION.get(key, 0)
    if direction == 0:
        return None
    candidates = [(v, means[v]) for v in ("concat_text_audio_visual", "no_gate", "multimodal") if means[v] is not None]
    if not candidates:
        return None
    if direction > 0:
        best = max(candidates, key=lambda x: x[1])
    else:
        best = min(candidates, key=lambda x: x[1])
    # Report ties: any variant within 1e-6 of best is a co-winner.
    tied = [v for v, x in candidates if abs(x - best[1]) < 1e-6]
    return tied


def fmt(v, digits=4):
    if v is None:
        return "n/a"
    if abs(v) >= 100:
        return f"{v:.1f}"
    return f"{v:.{digits}f}"


def build_report(runs: dict, out_md: Path | None):
    lines: list[str] = []

    def emit(line=""):
        lines.append(line)
        print(line)

    emit("# Full-metric comparison across every gate-ablation run\n")
    emit(f"Runs analyzed: {len(runs)}. Variants compared per metric: {', '.join(SHORT[v] for v in VARIANTS)}.")
    emit("Direction of improvement is baked into the win counts and 'best' column.\n")

    per_run_data: dict[str, dict] = {}
    all_keys: set[str] = set()
    for label, path in runs.items():
        out_dir = ROOT / path
        if not out_dir.exists():
            emit(f"\n> **skip** `{path}` — not found")
            continue
        data = collect_full(out_dir)
        counts = {SHORT[v]: len(data[v]) for v in VARIANTS if data[v]}
        emit(f"\n## {label}  —  `{path}`  ({counts})")
        per_run_data[label] = data
        for v in VARIANTS:
            for row in data[v].values():
                all_keys.update(row.keys())

        metric_keys = [k for k in sorted(all_keys) if DIRECTION.get(k, 0) != 0]
        # Print per-metric table for this run
        emit("")
        emit("| Metric | dir | text | concat | no-gate | gate | best (multi.) | concat vs no-gate | no-gate vs gate | concat vs gate |")
        emit("| --- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |")
        for key in metric_keys:
            direction = DIRECTION.get(key, 0)
            if direction == 0:
                continue
            means = variant_means(data, key)
            if all(m is None for m in means.values()):
                continue
            best = winner(means, key)
            best_txt = "/".join(SHORT[v] for v in best) if best else "-"
            arrow = "↑" if direction > 0 else "↓"
            row = [key.replace("embedding_cluster_metrics.", "").replace("topic_word_metrics.", ""), arrow]
            row += [fmt(means[v]) for v in VARIANTS]
            row += [best_txt]
            for l, r in PAIRS:
                t = paired_test(data, key, l, r)
                if t is None:
                    row.append("n/a")
                else:
                    p_s = "n/a" if t["p_value"] is None else f"{t['p_value']:.2g}"
                    row.append(f"{t['left_wins']}/{t['right_wins']}/{t['ties']}  p={p_s}")
            emit("| " + " | ".join(row) + " |")

    # ================================================================
    # Aggregate wins across runs
    # ================================================================
    emit("\n\n# Cross-run summary: how often each variant wins per metric\n")
    emit("For each metric we count how many of the eight runs pick each variant as the best "
         "(among concat / no-gate / gate). Ties split votes equally.\n")

    win_counter: dict[str, Counter] = defaultdict(Counter)
    for label, data in per_run_data.items():
        for key in [k for k in sorted(all_keys) if DIRECTION.get(k, 0) != 0]:
            means = variant_means(data, key)
            if all(m is None for m in means.values()):
                continue
            best = winner(means, key)
            if best is None:
                continue
            for v in best:
                win_counter[key][v] += 1 / len(best)

    emit("| Metric | dir | concat | no-gate | gate | runs |")
    emit("| --- | :---: | :---: | :---: | :---: | :---: |")
    for key in sorted(win_counter):
        direction = DIRECTION.get(key, 0)
        arrow = "↑" if direction > 0 else "↓"
        wc = win_counter[key]
        total = sum(wc.values())
        row = [
            key.replace("embedding_cluster_metrics.", "").replace("topic_word_metrics.", ""),
            arrow,
            f"{wc.get('concat_text_audio_visual', 0):.1f}",
            f"{wc.get('no_gate', 0):.1f}",
            f"{wc.get('multimodal', 0):.1f}",
            f"{total:.0f}",
        ]
        emit("| " + " | ".join(row) + " |")

    # ================================================================
    # Pooled paired Wilcoxon (all videos across all runs)
    # ================================================================
    emit("\n\n# Pooled paired-tests across all videos and all runs\n")
    emit("Combines every video from every run into one pool per pair. "
         "'left>right' counts videos where the left variant is better on the metric.\n")
    emit("| Metric | dir | pair | n | mean Δ (left-right) | left>right | right>left | ties | p |")
    emit("| --- | :---: | --- | ---: | ---: | :---: | :---: | :---: | :---: |")

    for key in [k for k in sorted(all_keys) if DIRECTION.get(k, 0) != 0]:
        direction = DIRECTION.get(key, 0)
        arrow = "↑" if direction > 0 else "↓"
        for l, r in PAIRS:
            all_lv, all_rv = [], []
            for label, data in per_run_data.items():
                lv, rv = paired(data, key, l, r)
                all_lv.append(lv); all_rv.append(rv)
            lv = np.concatenate(all_lv) if all_lv else np.array([])
            rv = np.concatenate(all_rv) if all_rv else np.array([])
            if lv.size == 0:
                continue
            if direction != 0:
                left_wins = int(np.sum((lv - rv) * direction > 0))
                right_wins = int(np.sum((rv - lv) * direction > 0))
            else:
                left_wins = int(np.sum(lv > rv)); right_wins = int(np.sum(rv > lv))
            ties = int(np.sum(lv == rv))
            try:
                _, p = wilcoxon(lv, rv)
                p_txt = f"{p:.2g}"
            except ValueError:
                p_txt = "n/a"
            emit(f"| {key.replace('embedding_cluster_metrics.', '').replace('topic_word_metrics.', '')}"
                 f" | {arrow} | {SHORT[l]} vs {SHORT[r]}"
                 f" | {lv.size} | {np.mean(lv - rv):+.4f}"
                 f" | {left_wins} | {right_wins} | {ties} | {p_txt} |")

    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\nWrote report to {out_md}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md", default=str(ROOT / "data" / "full_metric_comparison.md"),
                        help="Path to write the markdown report")
    args = parser.parse_args()
    build_report(RUNS, Path(args.md) if args.md else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
