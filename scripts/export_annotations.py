#!/usr/bin/env python3
"""
Export annotations from the SQLite database and compute inter-annotator agreement 
and coherence metrics, including Cohen's Kappa and ICC.
"""

import argparse
import json
import sqlite3
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr, pearsonr


# ---------------------------------------------------------------------------
# Cohen's Kappa (unweighted and linear-weighted)
# ---------------------------------------------------------------------------

def cohen_kappa(ratings_a: list, ratings_b: list, weighted: bool = False) -> float | None:
    """
    Compute Cohen's Kappa between two annotators.
    
    Args:
        ratings_a: List of ratings from annotator A.
        ratings_b: List of ratings from annotator B.
        weighted: If True, compute linear-weighted Kappa (for ordinal scales).
    
    Returns:
        Kappa value in [-1, 1], or None if not computable.
    """
    assert len(ratings_a) == len(ratings_b), "Rating lists must be same length"
    if len(ratings_a) < 2:
        return None

    categories = sorted(set(ratings_a) | set(ratings_b))
    n = len(ratings_a)
    k = len(categories)
    cat_index = {c: i for i, c in enumerate(categories)}

    # Observed agreement
    if weighted:
        # Linear weights: w_ij = 1 - |i-j|/(k-1)
        observed = 0.0
        expected = 0.0
        for a, b in zip(ratings_a, ratings_b):
            i, j = cat_index[a], cat_index[b]
            w = 1.0 - abs(i - j) / (k - 1) if k > 1 else 1.0
            observed += w
        observed /= n

        # Marginals
        freq_a = Counter(ratings_a)
        freq_b = Counter(ratings_b)
        for ci in categories:
            for cj in categories:
                i, j = cat_index[ci], cat_index[cj]
                w = 1.0 - abs(i - j) / (k - 1) if k > 1 else 1.0
                expected += w * (freq_a[ci] / n) * (freq_b[cj] / n)
    else:
        observed = sum(a == b for a, b in zip(ratings_a, ratings_b)) / n
        freq_a = Counter(ratings_a)
        freq_b = Counter(ratings_b)
        expected = sum(
            (freq_a[c] / n) * (freq_b[c] / n) for c in categories
        )

    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def interpret_kappa(kappa: float | None) -> str:
    """Landis & Koch (1977) interpretation."""
    if kappa is None:
        return "N/A"
    if kappa < 0:
        return "poor (less than chance)"
    if kappa < 0.20:
        return "slight"
    if kappa < 0.40:
        return "fair"
    if kappa < 0.60:
        return "moderate"
    if kappa < 0.80:
        return "substantial"
    return "almost perfect"


# ---------------------------------------------------------------------------
# Intraclass Correlation Coefficient (ICC 2,1) for topic matching
# ---------------------------------------------------------------------------

def icc_two_way_mixed(scores_matrix: list[list[float]]) -> float | None:
    """
    Compute ICC(2,1) — two-way mixed, single measures — for a matrix of
    shape (n_items x n_raters).
    
    This is the standard choice when raters are a fixed set judging
    a random sample of items.
    
    Returns:
        ICC value in [-1, 1], or None if not computable.
    """
    data = np.array(scores_matrix, dtype=float)
    n, k = data.shape  # n items, k raters

    if n < 2 or k < 2:
        return None

    grand_mean = data.mean()
    # Sum of squares
    ss_rows = k * np.sum((data.mean(axis=1) - grand_mean) ** 2)
    ss_cols = n * np.sum((data.mean(axis=0) - grand_mean) ** 2)
    ss_error = np.sum((data - data.mean(axis=1, keepdims=True)
                            - data.mean(axis=0, keepdims=True)
                            + grand_mean) ** 2)
    ss_total = np.sum((data - grand_mean) ** 2)

    df_rows = n - 1
    df_cols = k - 1
    df_error = (n - 1) * (k - 1)

    ms_rows = ss_rows / df_rows if df_rows > 0 else 0
    ms_cols = ss_cols / df_cols if df_cols > 0 else 0
    ms_error = ss_error / df_error if df_error > 0 else 0

    icc = (ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n)
    return float(icc)


# ---------------------------------------------------------------------------
# Database fetch
# ---------------------------------------------------------------------------

def get_annotations_by_point(
    db_path: Path,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    query = """
    SELECT 
        t.point_id, t.task_type, t.assignment_index,
        json_extract(t.payload_json, '$.topic') as topic,
        json_extract(t.payload_json, '$.topic_name') as topic_name,
        json_extract(t.payload_json, '$.video') as video,
        t.payload_json,
        t.response_json, u.username as completed_by, t.completed_at
    FROM tasks t
    LEFT JOIN users u ON u.id = t.completed_by_user_id
    WHERE t.status = 'completed'
    ORDER BY t.point_id, t.task_type, t.assignment_index
    """

    rows = conn.execute(query).fetchall()
    conn.close()

    result = defaultdict(list)
    for row in rows:
        completed_by = row["completed_by"]
        if completed_by and (
            "test" in completed_by.lower() or "home" in completed_by.lower()
        ):
            continue
        key = (row["point_id"], row["task_type"])
        payload = json.loads(row["payload_json"]) if row["payload_json"] else None
        result[key].append(
            {
                "point_id": row["point_id"],
                "task_type": row["task_type"],
                "assignment_index": row["assignment_index"],
                "topic": int(row["topic"]) if row["topic"] else None,
                "topic_name": row["topic_name"],
                "video": row["video"],
                "response": (
                    json.loads(row["response_json"]) if row["response_json"] else None
                ),
                "payload": payload,
                "completed_by": row["completed_by"],
                "completed_at": row["completed_at"],
            }
        )
    return result


# ---------------------------------------------------------------------------
# Per-pair agreement
# ---------------------------------------------------------------------------

def _resolve_intrusion_index(resp: dict | None) -> int | None:
    if not isinstance(resp, dict):
        return None
    orig = resp.get("selected_image_original_index")
    if orig is not None:
        try:
            return int(orig)
        except Exception:
            pass
    idx = resp.get("selected_image_index")
    try:
        return int(idx) if idx is not None else None
    except Exception:
        return None


def _ground_truth_from_payload(payload: dict | None) -> int | None:
    if not isinstance(payload, dict):
        return None
    images = payload.get("images")
    if isinstance(images, list) and images:
        return len(images)  # intruder appended as last image (1-indexed)
    intr = payload.get("intruder")
    if isinstance(intr, dict) and isinstance(images, list):
        frame = intr.get("frame")
        for i, im in enumerate(images):
            try:
                if frame in im or im in frame:
                    return i + 1
            except Exception:
                continue
    return None


def compute_image_intrusion_agreement(pair: list[dict]) -> dict[str, Any]:
    """
    Compute per-pair metrics for image intrusion task.
    GT is resolved from payload; annotator selections are compared to GT.
    """
    # Resolve GT from payload (preferred) or from responses
    gt = None
    for a in pair:
        gt = _ground_truth_from_payload(a.get("payload"))
        if gt is not None:
            break
    if gt is None:
        # fallback: majority vote of selected_image_original_index across annotators
        candidates = []
        for a in pair:
            idx = _resolve_intrusion_index(a.get("response"))
            if idx is not None:
                candidates.append(idx)
        if candidates:
            gt = Counter(candidates).most_common(1)[0][0]

    resolved = [_resolve_intrusion_index(a.get("response")) for a in pair]
    correct_flags = [
        (idx == gt) if (idx is not None and gt is not None) else None
        for idx in resolved
    ]

    # Pair-level agreement: both annotators selected the same index
    # (regardless of GT — measures reliability, not accuracy)
    if len(resolved) >= 2 and all(r is not None for r in resolved):
        pair_agreement = len(set(resolved)) == 1
    else:
        pair_agreement = None

    out = {
        "ground_truth_index": gt,
        "pair_agreement": pair_agreement,   # both picked same image
        "annotators": [
            {
                "annotator": a.get("completed_by"),
                "resolved_index": resolved[i],
                "selected_gt": correct_flags[i],
            }
            for i, a in enumerate(pair)
        ],
    }
    return out


def compute_topic_matching_agreement(pair: list[dict]) -> dict[str, Any]:
    """
    Compute per-pair metrics for topic matching (1-5 scale).
    """
    scores = []
    annotators = []
    for a in pair:
        resp = a.get("response") or {}
        score = resp.get("match_score")
        if isinstance(score, (int, float)):
            scores.append(float(score))
            annotators.append(a.get("completed_by"))

    if not scores:
        return {"n_annotators": 0, "scores": [], "coherence_score": None}

    out = {
        "n_annotators": len(scores),
        "annotators": annotators,
        "scores": scores,
        "coherence_score": float(np.mean(scores)),
    }
    # Exact agreement (strict) and near-agreement (within 1 point)
    if len(scores) >= 2:
        out["exact_agreement"] = all(s == scores[0] for s in scores)
        out["near_agreement"] = (max(scores) - min(scores)) <= 1.0
    return out


# ---------------------------------------------------------------------------
# Global IAA computation
# ---------------------------------------------------------------------------

def compute_global_iaa(
    image_intrusion_pairs: list[dict],
    topic_matching_pairs: list[dict],
) -> dict[str, Any]:
    """
    Compute corpus-level IAA metrics:
    - Cohen's Kappa (unweighted) for image intrusion (binary: correct/incorrect per annotator)
    - Cohen's Kappa (linear-weighted) for topic matching (1-5 ordinal scale)
    - ICC(2,1) for topic matching
    - Spearman and Pearson correlation for topic matching scores
    """
    iaa = {}

    # --- Image intrusion: unweighted Cohen's Kappa ---
    # Each item: both annotators either selected GT (1) or not (0)
    intrusion_a, intrusion_b = [], []
    for p in image_intrusion_pairs:
        anns = p.get("annotators", [])
        if len(anns) >= 2:
            flag_a = anns[0].get("selected_gt")
            flag_b = anns[1].get("selected_gt")
            if flag_a is not None and flag_b is not None:
                intrusion_a.append(int(flag_a))
                intrusion_b.append(int(flag_b))

    if intrusion_a:
        kappa_intrusion = cohen_kappa(intrusion_a, intrusion_b, weighted=False)
        iaa["image_intrusion"] = {
            "n_pairs": len(intrusion_a),
            "cohen_kappa": round(kappa_intrusion, 4) if kappa_intrusion is not None else None,
            "cohen_kappa_interpretation": interpret_kappa(kappa_intrusion),
            "raw_agreement": round(
                sum(a == b for a, b in zip(intrusion_a, intrusion_b)) / len(intrusion_a), 4
            ),
        }
    else:
        iaa["image_intrusion"] = {"n_pairs": 0, "cohen_kappa": None}

    # --- Topic matching: weighted Kappa + ICC + correlations ---
    matching_a, matching_b = [], []
    scores_matrix = []   # for ICC: shape (n_items x 2)

    for p in topic_matching_pairs:
        scores = p.get("scores", [])
        if len(scores) >= 2:
            matching_a.append(int(scores[0]))
            matching_b.append(int(scores[1]))
            scores_matrix.append([scores[0], scores[1]])

    if matching_a:
        kappa_matching = cohen_kappa(matching_a, matching_b, weighted=True)
        icc = icc_two_way_mixed(scores_matrix)
        spearman_r, spearman_p = spearmanr(matching_a, matching_b)
        pearson_r, pearson_p = pearsonr(matching_a, matching_b)

        iaa["topic_matching"] = {
            "n_pairs": len(matching_a),
            "cohen_kappa_weighted": round(kappa_matching, 4) if kappa_matching is not None else None,
            "cohen_kappa_interpretation": interpret_kappa(kappa_matching),
            "icc_2_1": round(icc, 4) if icc is not None else None,
            "spearman_r": round(float(spearman_r), 4),
            "spearman_p": round(float(spearman_p), 4),
            "pearson_r": round(float(pearson_r), 4),
            "pearson_p": round(float(pearson_p), 4),
            "raw_agreement": round(
                sum(a == b for a, b in zip(matching_a, matching_b)) / len(matching_a), 4
            ),
            "near_agreement_rate": round(
                sum(abs(a - b) <= 1 for a, b in zip(matching_a, matching_b)) / len(matching_a), 4
            ),
        }
    else:
        iaa["topic_matching"] = {"n_pairs": 0, "cohen_kappa_weighted": None}

    return iaa


# ---------------------------------------------------------------------------
# Main export
# ---------------------------------------------------------------------------

def export_annotations(db_path: Path, output_path: Path) -> None:
    annotations_by_point = get_annotations_by_point(db_path)

    image_intrusion_pairs = []
    topic_matching_pairs = []
    topic_scores = defaultdict(
        lambda: {
            "coherence_scores": [],
            "agreement_count": 0,
            "disagreement_count": 0,
        }
    )

    for (point_id, task_type), pair in annotations_by_point.items():
        if task_type == "image_intrusion":
            result = compute_image_intrusion_agreement(pair)
            result["point_id"] = point_id
            result["topic"] = pair[0]["topic"] if pair else None
            result["topic_name"] = pair[0]["topic_name"] if pair else None
            result["video"] = pair[0]["video"] if pair else None
            image_intrusion_pairs.append(result)

            if pair and pair[0]["topic"] is not None:
                topic = pair[0]["topic"]
                # count pairs where both annotators were correct
                flags = [
                    a.get("selected_gt")
                    for a in result.get("annotators", [])
                ]
                if all(f is True for f in flags if f is not None):
                    topic_scores[topic]["agreement_count"] += 1
                elif any(f is False for f in flags if f is not None):
                    topic_scores[topic]["disagreement_count"] += 1

        elif task_type == "topic_matching":
            result = compute_topic_matching_agreement(pair)
            result["point_id"] = point_id
            result["topic"] = pair[0]["topic"] if pair else None
            result["topic_name"] = pair[0]["topic_name"] if pair else None
            result["video"] = pair[0]["video"] if pair else None
            topic_matching_pairs.append(result)

            if pair and pair[0]["topic"] is not None:
                topic = pair[0]["topic"]
                if result.get("coherence_score") is not None:
                    topic_scores[topic]["coherence_scores"].append(
                        result["coherence_score"]
                    )
                if result.get("exact_agreement") is True:
                    topic_scores[topic]["agreement_count"] += 1
                elif result.get("exact_agreement") is False:
                    topic_scores[topic]["disagreement_count"] += 1

    # Topic-level summaries
    topic_summaries = {}
    for topic, stats in sorted(topic_scores.items()):
        total = stats["agreement_count"] + stats["disagreement_count"]
        topic_summaries[topic] = {
            "agreement_rate": stats["agreement_count"] / total if total > 0 else None,
            "coherence_mean": (
                float(np.mean(stats["coherence_scores"]))
                if stats["coherence_scores"]
                else None
            ),
            "coherence_std": (
                float(np.std(stats["coherence_scores"]))
                if len(stats["coherence_scores"]) > 1
                else None
            ),
        }

    # Overall accuracy metrics
    total_annotations = 0
    total_correct = 0
    annotator_stats = defaultdict(
        lambda: {"intrusion_annotations": 0, "intrusion_correct": 0}
    )
    for p in image_intrusion_pairs:
        for a in p.get("annotators", []):
            name = a.get("annotator") or "unknown"
            sel = a.get("resolved_index")
            if sel is None:
                continue
            total_annotations += 1
            annotator_stats[name]["intrusion_annotations"] += 1
            if a.get("selected_gt") is True:
                total_correct += 1
                annotator_stats[name]["intrusion_correct"] += 1

    for name, stats in annotator_stats.items():
        n = stats["intrusion_annotations"]
        stats["intrusion_accuracy"] = stats["intrusion_correct"] / n if n > 0 else None

    matching_coherences = [
        p["coherence_score"]
        for p in topic_matching_pairs
        if p.get("coherence_score") is not None
    ]

    # --- IAA ---
    iaa_metrics = compute_global_iaa(image_intrusion_pairs, topic_matching_pairs)

    overall_metrics = {
        "image_intrusion": {
            "total_pairs": len(image_intrusion_pairs),
            "total_annotations": total_annotations,
            "total_correct": total_correct,
            "accuracy": (
                round(total_correct / total_annotations, 4)
                if total_annotations > 0
                else None
            ),
            "pair_agreement_rate": round(
                np.mean(
                    [
                        p["pair_agreement"]
                        for p in image_intrusion_pairs
                        if p.get("pair_agreement") is not None
                    ]
                ),
                4,
            ) if any(p.get("pair_agreement") is not None for p in image_intrusion_pairs) else None,
        },
        "topic_matching": {
            "total_pairs": len(topic_matching_pairs),
            "coherence_mean": (
                round(float(np.mean(matching_coherences)), 4)
                if matching_coherences
                else None
            ),
            "coherence_std": (
                round(float(np.std(matching_coherences)), 4)
                if len(matching_coherences) > 1
                else None
            ),
            "near_agreement_rate": round(
                np.mean(
                    [
                        p["near_agreement"]
                        for p in topic_matching_pairs
                        if p.get("near_agreement") is not None
                    ]
                ),
                4,
            ) if any(p.get("near_agreement") is not None for p in topic_matching_pairs) else None,
        },
        "iaa": iaa_metrics,
        "annotator_stats": dict(annotator_stats),
    }

    output = {
        "metadata": {"database": str(db_path), "output_file": str(output_path)},
        "overall_metrics": overall_metrics,
        "topic_summaries": topic_summaries,
        "image_intrusion_pairs": image_intrusion_pairs,
        "topic_matching_pairs": topic_matching_pairs,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"✓ Exported annotations to {output_path}")
    print("\n── Overall Metrics ──────────────────────────────")
    print(f"  Intrusion accuracy : {overall_metrics['image_intrusion']['accuracy']:.2%}" if overall_metrics['image_intrusion']['accuracy'] else "  Intrusion accuracy : N/A")
    print(f"  Matching coherence : {overall_metrics['topic_matching']['coherence_mean']:.2f} (SD={overall_metrics['topic_matching']['coherence_std']:.2f})" if overall_metrics['topic_matching']['coherence_mean'] else "  Matching coherence : N/A")
    print("\n── Inter-Annotator Agreement ────────────────────")
    ii = iaa_metrics.get("image_intrusion", {})
    tm = iaa_metrics.get("topic_matching", {})
    print(f"  Intrusion  κ (unweighted) : {ii.get('cohen_kappa')}  [{ii.get('cohen_kappa_interpretation')}]")
    print(f"  Matching   κ (weighted)   : {tm.get('cohen_kappa_weighted')}  [{tm.get('cohen_kappa_interpretation')}]")
    print(f"  Matching   ICC(2,1)       : {tm.get('icc_2_1')}")
    print(f"  Matching   Spearman r     : {tm.get('spearman_r')}  (p={tm.get('spearman_p')})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export annotations and compute IAA metrics")
    parser.add_argument("--db", type=Path, default=Path("data/annotation.sqlite3"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.db.exists():
        print(f"Error: Database not found at {args.db}")
        return
    export_annotations(args.db, args.output)


if __name__ == "__main__":
    main()