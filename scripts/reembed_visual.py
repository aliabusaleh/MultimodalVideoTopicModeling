#!/usr/bin/env python3
"""Regenerate visual embeddings for every processed video.

The prior visual_embeddings.npy files were produced by a vLLM backend run whose
API returned all-zero vectors, so the "multimodal" pipeline was effectively
text + audio + 0. This script re-runs only the CLIP stage over the cached
frames, overwrites visual_embeddings.npy with real openCLIP embeddings, and
recomputes fused_embeddings.npy on top of them.

Example:
    python scripts/reembed_visual.py --config configs/default.yaml --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.fusion.co_sim_gated import similarity_gated_concatenation  # noqa: E402
from src.utils import load_json, save_numpy  # noqa: E402
from src.video.clip_embeddings import embed_frames_per_segment, to_segment_matrix  # noqa: E402


def already_real(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        arr = np.load(path)
    except Exception:
        return False
    return arr.size > 0 and bool((arr != 0).any())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--processed-dir", default=None, help="Override paths.processed_dir")
    parser.add_argument("--device", default=None, help="Override clip.device (e.g. cuda:0 under Slurm)")
    parser.add_argument(
        "--backend",
        default=None,
        choices=[None, "clip", "signlip", "vllm_api"],
        help="Override clip.backend (e.g. 'signlip' to swap in SigLIP-SO400M)",
    )
    parser.add_argument(
        "--out-suffix",
        default="",
        help="Suffix for the written files (e.g. '_siglip' writes visual_embeddings_siglip.npy). "
        "Default '' overwrites the canonical files in place.",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Keep visual files that are already non-zero")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N videos (smoke test)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    processed_root = Path(args.processed_dir or cfg.get("paths", "processed_dir", default="data/processed"))
    stems = sorted(p.name for p in processed_root.iterdir() if p.is_dir())
    if args.limit is not None:
        stems = stems[: args.limit]

    device = args.device or str(cfg.get("clip", "device", default="cuda"))
    backend = args.backend or str(cfg.get("clip", "backend", default="clip"))
    clip_kwargs = dict(
        model_name=str(cfg.get("clip", "model_name", default="ViT-B-32")),
        pretrained=str(cfg.get("clip", "pretrained", default="laion2b_s34b_b79k")),
        signlip_model_name=str(cfg.get("clip", "signlip_model_name", default="ViT-SO400M-14-SigLIP-384")),
        signlip_pretrained=str(cfg.get("clip", "signlip_pretrained", default="webli")),
        device=device,
        backend=backend,
        vllm_base_url=str(cfg.get("clip", "vllm_base_url", default="")),
        vllm_endpoint=str(cfg.get("clip", "vllm_endpoint", default="")),
        vllm_model=str(cfg.get("clip", "vllm_model", default="")),
        vllm_api_key_env=cfg.get("clip", "vllm_api_key_env", default=None),
        vllm_timeout_s=float(cfg.get("clip", "vllm_timeout_s", default=60.0)),
        fallback_embedding_dim=int(cfg.get("clip", "fallback_embedding_dim", default=512)),
    )
    weight_audio = float(cfg.get("fusion", "weight_audio", default=0.5))
    weight_visual = float(cfg.get("fusion", "weight_visual", default=0.5))

    print(f"Re-embed visual over {len(stems)} videos ({backend}) from {processed_root}")
    ok = bad = skipped = 0

    suffix = args.out_suffix or ""
    visual_name = f"visual_embeddings{suffix}.npy"
    fused_name = f"fused_embeddings{suffix}.npy"
    print(f"Writing {visual_name} (and {fused_name}) per video")

    for index, stem in enumerate(stems, start=1):
        proc = processed_root / stem
        seg_path = proc / "segments.json"
        frames_path = proc / "segment_frames.json"
        visual_path = proc / visual_name
        audio_path = proc / "audio_embeddings.npy"

        if not seg_path.exists() or not frames_path.exists():
            print(f"[{index}/{len(stems)}] [SKIP] {stem}: missing segments.json or segment_frames.json")
            skipped += 1
            continue

        if args.skip_existing and already_real(visual_path):
            print(f"[{index}/{len(stems)}] [SKIP] {stem}: visual already non-zero")
            skipped += 1
            continue

        try:
            segments = load_json(seg_path)
            raw_frames = load_json(frames_path)
            # segment_frames.json comes back with str keys; the pipeline used to
            # crash silently on that. Coerce here to be safe.
            segment_to_frames = {int(k): v for k, v in raw_frames.items()}
            frame_paths = [p for paths in segment_to_frames.values() for p in paths]
            missing = [p for p in frame_paths[:5] if not Path(p).exists()]
            if missing:
                print(f"[{index}/{len(stems)}] [SKIP] {stem}: sample frame missing on disk ({missing[0]})")
                skipped += 1
                continue

            visual_map = embed_frames_per_segment(segment_to_frames=segment_to_frames, **clip_kwargs)
            visual_vectors = to_segment_matrix(segments, visual_map)

            nonzero = int((visual_vectors != 0).any(axis=1).sum())
            if nonzero == 0:
                print(f"[{index}/{len(stems)}] [FAIL] {stem}: embedder returned only zeros")
                bad += 1
                continue

            save_numpy(visual_path, visual_vectors)

            # Refresh fused_embeddings.npy so the fusion metric spaces reflect the
            # real visual too. The topic stage rebuilds its own multimodal file.
            if audio_path.exists():
                audio_vectors = np.load(audio_path)
                if len(audio_vectors) == len(visual_vectors):
                    fused = similarity_gated_concatenation(
                        audio_vectors, visual_vectors,
                        weight_audio=weight_audio, weight_visual=weight_visual,
                    )
                    save_numpy(proc / fused_name, fused)

            print(
                f"[{index}/{len(stems)}] {stem}: shape={visual_vectors.shape} "
                f"nonzero={nonzero}/{visual_vectors.shape[0]}"
            )
            ok += 1
        except Exception as exc:
            print(f"[{index}/{len(stems)}] [ERROR] {stem}: {exc}")
            bad += 1

    print(f"\nDone. ok={ok} bad={bad} skipped={skipped} total={len(stems)}")
    return 0 if bad == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
