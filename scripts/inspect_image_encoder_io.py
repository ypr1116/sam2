#!/usr/bin/env python3
"""Inspect SAM 2 image encoder inputs/outputs for one image."""

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

DEFAULT_CHECKPOINT = "checkpoints/sam2.1_hiera_tiny.pt"
DEFAULT_MODEL_CFG = "configs/sam2.1/sam2.1_hiera_t.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a SAM 2 tiny image predictor, run set_image(image), and print encoder feature shapes."
    )
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=f"SAM 2 checkpoint path. Default: {DEFAULT_CHECKPOINT}",
    )
    parser.add_argument(
        "--model-cfg",
        default=DEFAULT_MODEL_CFG,
        help=f"SAM 2 model config name/path. Default: {DEFAULT_MODEL_CFG}",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inspection device. 'auto' uses CUDA when available. Default: auto",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--output",
        default=None,
        help="Path to save JSON summary. Default: outputs/image_encoder_io_summary.json",
    )
    output_group.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory for image_encoder_io_summary.json. "
            "Example: --output-dir outputs/debug_encoder_truck"
        ),
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available.")
    return device_arg


def autocast_context(device: str):
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def tensor_summary(tensor: torch.Tensor) -> dict[str, object]:
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    output_path = (
        Path(args.output_dir) / "image_encoder_io_summary.json"
        if args.output_dir is not None
        else Path(args.output or "outputs/image_encoder_io_summary.json")
    )
    device = resolve_device(args.device)

    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    original_size = [int(image_np.shape[0]), int(image_np.shape[1])]

    sam_model = build_sam2(args.model_cfg, args.checkpoint, device=device)
    predictor = SAM2ImagePredictor(sam_model)

    with torch.inference_mode(), autocast_context(device):
        predictor.set_image(image_np)

    features = predictor._features
    if features is None:
        raise RuntimeError("predictor.set_image did not produce image features.")

    image_embed = features["image_embed"]
    high_res_feats = features["high_res_feats"]
    summary = {
        "image": str(image_path),
        "original_size_hw": original_size,
        "device": str(predictor.device),
        "image_embed": tensor_summary(image_embed),
        "high_res_feats": [tensor_summary(feat) for feat in high_res_feats],
    }

    print(f"Original image size (H, W): {tuple(original_size)}")
    print(f"Device: {summary['device']}")
    print(f"image_embed shape: {tuple(image_embed.shape)}, dtype: {image_embed.dtype}")
    for idx, feat in enumerate(high_res_feats):
        print(f"high_res_feats[{idx}] shape: {tuple(feat.shape)}, dtype: {feat.dtype}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved summary to {output_path}")


if __name__ == "__main__":
    main()
