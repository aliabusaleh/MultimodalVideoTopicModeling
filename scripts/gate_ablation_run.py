#!/usr/bin/env python3
"""Gate ablation driver: "Concat+Interactions (no gate)" vs. the gated fusion.

For every processed video it loads the cached ASR segments and the cached audio
and visual embeddings, encodes the text once, and then builds each requested
fusion variant from *the same* inputs:

    multimodal                 gated:    s_i computed from cross-modal similarity
    no_gate                    ablation: s_i = 1, identical blocks + interactions
    concat_text_audio_visual   plain L2-normalized concatenation, no interactions
    text                       text-only baseline

Each variant gets its own BERTopic run and its own metrics file, so the only
thing that differs between ``multimodal`` and ``no_gate`` is the gate itself.

The original video files are not needed (and are no longer on disk); everything
is read from ``paths.processed_dir``.

Example:
    python3 scripts/gate_ablation_run.py \
        --config configs/default.yaml \
        --output-dir data/output_gate_ablation
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.config import ensure_dir, load_config  # noqa: E402
from src.evaluation.metrics import compute_numeric_metrics  # noqa: E402
from src.fusion.co_sim_gated import (  # noqa: E402
    naive_concatenation,
    similarity_gated_concatenation_multimodal,
)
from src.topic.bertopic_runner import encode_text_segments, run_bertopic  # noqa: E402
from src.utils import load_json, save_json  # noqa: E402

ALL_VARIANTS = ["text", "multimodal", "no_gate", "concat_text_audio_visual"]

BASE_REQUIRED = ("segments.json", "audio_embeddings.npy")


def required_files(visual_suffix: str = "") -> tuple[str, ...]:
    return BASE_REQUIRED + (f"visual_embeddings{visual_suffix}.npy",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml", help="Pipeline config")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data" / "output_gate_ablation"),
        help="Output root (kept separate from the main run's outputs)",
    )
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="Override paths.processed_dir from the config",
    )
    parser.add_argument(
        "--variants",
        default=",".join(ALL_VARIANTS),
        help=f"Comma-separated subset of {ALL_VARIANTS}",
    )
    parser.add_argument(
        "--from-date",
        default=None,
        help="Only process stems whose leading date is >= this (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--to-date",
        default=None,
        help="Only process stems whose leading date is <= this (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override topic.sentence_model_device (e.g. cuda:0 when Slurm exposes a single GPU shard)",
    )
    parser.add_argument(
        "--run-tag",
        default=None,
        help="Label for this run; also used as the process name in ps/top output",
    )
    parser.add_argument(
        "--visual-suffix",
        default="",
        help="Read visual_embeddings{suffix}.npy / fused_embeddings{suffix}.npy instead of "
        "the canonical files (e.g. '_siglip' for the SigLIP backend).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process at most N stems (smoke test)")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip stems whose metric files already exist for every requested variant",
    )
    return parser.parse_args()


def set_process_name(tag: str) -> None:
    """Rename the process so ps/top/py-spy show the run, not a bare 'python'.

    nvidia-smi reports the interpreter path instead, which the Slurm script
    handles by launching through a per-run symlink.
    """
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        # PR_SET_NAME = 15; the kernel truncates comm to 15 characters.
        libc.prctl(15, tag.encode("utf-8")[:15] + b"\0", 0, 0, 0)
    except Exception:
        pass


def stem_date(stem: str) -> str | None:
    head = stem.split("_")[0]
    try:
        datetime.strptime(head, "%Y-%m-%d")
    except ValueError:
        return None
    return head


def discover_stems(
    processed_root: Path,
    from_date: str | None,
    to_date: str | None,
    visual_suffix: str = "",
) -> list[str]:
    required = required_files(visual_suffix)
    stems = []
    for path in sorted(processed_root.iterdir()):
        if not path.is_dir() or not all((path / name).exists() for name in required):
            continue
        date = stem_date(path.name)
        if from_date and (date is None or date < from_date):
            continue
        if to_date and (date is None or date > to_date):
            continue
        stems.append(path.name)
    return stems


def build_variant(
    name: str,
    *,
    text_vectors: np.ndarray,
    audio_vectors: np.ndarray,
    visual_vectors: np.ndarray,
    cfg: Any,
) -> np.ndarray | None:
    if name == "text":
        return None  # BERTopic encodes the text itself
    weights = dict(
        weight_text=float(cfg.get("topic", "weight_text", default=0.34)),
        weight_audio=float(cfg.get("topic", "weight_audio", default=0.33)),
        weight_visual=float(cfg.get("topic", "weight_visual", default=0.33)),
    )
    if name == "multimodal":
        return similarity_gated_concatenation_multimodal(
            text_vectors=text_vectors,
            audio_vectors=audio_vectors,
            visual_vectors=visual_vectors,
            use_gate=True,
            **weights,
        )
    if name == "no_gate":
        return similarity_gated_concatenation_multimodal(
            text_vectors=text_vectors,
            audio_vectors=audio_vectors,
            visual_vectors=visual_vectors,
            use_gate=False,
            **weights,
        )
    if name == "concat_text_audio_visual":
        return naive_concatenation(text_vectors, audio_vectors, visual_vectors)
    raise ValueError(f"Unknown variant: {name}")


def main() -> int:
    args = parse_args()
    if args.run_tag:
        set_process_name(args.run_tag)
    cfg = load_config(args.config)
    config_path = str(Path(args.config).resolve())
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in ALL_VARIANTS]
    if unknown:
        print(f"Unknown variants: {unknown}; allowed: {ALL_VARIANTS}")
        return 1

    processed_root = Path(args.processed_dir or cfg.get("paths", "processed_dir", default="data/processed"))
    output_root = Path(args.output_dir)
    ensure_dir(output_root)

    visual_suffix = args.visual_suffix or ""
    visual_name = f"visual_embeddings{visual_suffix}.npy"
    fused_name = f"fused_embeddings{visual_suffix}.npy"
    no_gate_visual_name = f"multimodal_topic_embeddings_no_gate{visual_suffix}.npy"
    gated_visual_name = f"multimodal_topic_embeddings{visual_suffix}.npy"
    # Score the per-space cluster metrics against whichever backend fed this
    # ablation, so the SigLIP run reports SigLIP visuals rather than an
    # unrelated openCLIP file that happens to still be on disk.
    embedding_files = {
        "visual_embeddings": visual_name,
        "fused_embeddings": fused_name,
        "multimodal_topic_embeddings": gated_visual_name,
        "multimodal_topic_embeddings_no_gate": no_gate_visual_name,
    }

    stems = discover_stems(processed_root, args.from_date, args.to_date, visual_suffix=visual_suffix)
    if args.limit is not None:
        # --limit 0 discovers and reports without running anything.
        stems = stems[: args.limit]
    if not stems:
        print(f"No processed videos to run under {processed_root}")
        return 0 if args.limit == 0 else 1

    print(f"Gate ablation over {len(stems)} videos, variants={variants}")
    print(f"processed={processed_root}\noutput={output_root}\n")

    sentence_model = str(cfg.get("topic", "sentence_model", default="all-mpnet-base-v2"))
    device = args.device or str(cfg.get("topic", "sentence_model_device", default="cuda"))
    min_topic_size = int(cfg.get("topic", "min_topic_size", default=5))
    stopword_language = str(cfg.get("topic", "stopword_language", default="en"))
    raw_seed_topics = cfg.get("topic", "seed_topic_list", default=[])
    topic_mode = str(cfg.get("topic", "mode", default="unsupervised")).strip().lower()
    seed_topic_list = None
    if topic_mode in {"guided", "semi-supervised", "semi_supervised"} and raw_seed_topics:
        seed_topic_list = raw_seed_topics

    per_variant_payloads: dict[str, list[dict[str, Any]]] = {v: [] for v in variants}
    processed_count = 0

    for index, stem in enumerate(stems, start=1):
        processed_dir = processed_root / stem
        output_dir = output_root / stem
        ensure_dir(output_dir)

        if args.skip_existing and all(
            (output_dir / f"metrics_{variant}.json").exists() for variant in variants
        ):
            print(f"[{index}/{len(stems)}] [SKIP] {stem}")
            for variant in variants:
                per_variant_payloads[variant].append(load_json(output_dir / f"metrics_{variant}.json"))
            processed_count += 1
            continue

        print(f"[{index}/{len(stems)}] {stem}")
        try:
            segments = load_json(processed_dir / "segments.json")
            audio_vectors = np.load(processed_dir / "audio_embeddings.npy")
            visual_vectors = np.load(processed_dir / visual_name)
            if not segments:
                raise RuntimeError("empty segments.json")
            if len(audio_vectors) != len(segments) or len(visual_vectors) != len(segments):
                raise RuntimeError(
                    "cached embeddings do not match segment count "
                    f"({len(audio_vectors)}/{len(visual_vectors)} vs {len(segments)})"
                )

            text_vectors = encode_text_segments(
                segments,
                sentence_model_name=sentence_model,
                device=device,
                show_progress=False,
            )

            for variant in variants:
                embeddings = build_variant(
                    variant,
                    text_vectors=text_vectors,
                    audio_vectors=audio_vectors,
                    visual_vectors=visual_vectors,
                    cfg=cfg,
                )
                if variant in {"multimodal", "no_gate"} and embeddings is not None:
                    # Persisted so the metrics stage can also score these spaces.
                    # Written atomically: concurrent ablation jobs (e.g. seeded and
                    # seedless) share data/processed and would otherwise race here.
                    target_name = no_gate_visual_name if variant == "no_gate" else gated_visual_name
                    tmp_path = processed_dir / f".{variant}_{os.getpid()}.npy"
                    np.save(tmp_path, embeddings)
                    os.replace(tmp_path, processed_dir / target_name)

                model, topics, _ = run_bertopic(
                    segments,
                    sentence_model_name=sentence_model,
                    min_topic_size=min_topic_size,
                    seed_topic_list=seed_topic_list,
                    precomputed_embeddings=embeddings,
                    device=device,
                    stopword_language=stopword_language,
                )
                variant_segments = [dict(seg) for seg in segments]
                for seg, topic in zip(variant_segments, topics):
                    seg["topic"] = int(topic)

                topic_info = model.get_topic_info().to_dict(orient="records")
                save_json(output_dir / f"topic_info_{variant}.json", topic_info)
                save_json(output_dir / f"segments_enriched_{variant}.json", variant_segments)

                metrics = compute_numeric_metrics(
                    segments=variant_segments,
                    processed_dir=processed_dir,
                    output_dir=output_dir,
                    topic_info_override=topic_info,
                    embedding_files=embedding_files,
                )
                payload = {
                    "meta": {
                        "timestamp_utc": timestamp_utc,
                        "config_path": config_path,
                        "stem": stem,
                        "source_name": variant,
                        "gate": variant != "no_gate",
                        "visual_suffix": visual_suffix,
                    },
                    "metrics": metrics,
                }
                save_json(output_dir / f"metrics_{variant}.json", payload)
                per_variant_payloads[variant].append(payload)

                print(
                    f"    {variant:<26} topics={metrics['num_topics_excluding_noise']:>3} "
                    f"noise={metrics['noise_ratio']:.4f} "
                    f"transition={metrics['topic_transition_rate']:.4f}"
                )
            processed_count += 1
        except Exception as exc:  # keep going; one bad video should not kill the sweep
            print(f"    [ERROR] {stem}: {exc}")
            continue

    aggregate = {
        "meta": {
            "timestamp_utc": timestamp_utc,
            "config_path": config_path,
            "config": cfg.raw,
            "variants": variants,
            "processed_dir": str(processed_root),
        },
        "video_count": processed_count,
        "sources": {},
    }
    for variant, payloads in per_variant_payloads.items():
        if not payloads:
            continue
        keys = sorted({k for p in payloads for k, v in p["metrics"].items() if isinstance(v, (int, float))})
        aggregate["sources"][variant] = {
            "video_count": len(payloads),
            "mean": {
                key: float(np.mean([p["metrics"][key] for p in payloads if p["metrics"].get(key) is not None]))
                for key in keys
            },
        }

    save_json(output_root / "metrics_gate_ablation.json", aggregate)
    safe_timestamp = timestamp_utc.replace(":", "-")
    save_json(output_root / f"metrics_gate_ablation_{safe_timestamp}.json", aggregate)
    print(f"\nProcessed {processed_count}/{len(stems)} videos -> {output_root}/metrics_gate_ablation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
