#!/usr/bin/env python3
"""Run SAM 2 single-image prompt segmentation with multi-round refinement."""

import argparse
import contextlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

DEFAULT_CHECKPOINT = "checkpoints/sam2.1_hiera_tiny.pt"
DEFAULT_MODEL_CFG = "configs/sam2.1/sam2.1_hiera_t.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Segment objects in a single image with SAM 2 prompts. "
            "Each object may contain multiple prompt-refinement rounds."
        )
    )
    parser.add_argument("--image", required=True, help="Input image path.")
    parser.add_argument(
        "--config",
        required=True,
        help="Prompt JSON path. See configs/demo_single_image_prompts.json.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for per-image outputs. Default: outputs",
    )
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
        help="Inference device. 'auto' uses CUDA when available. Default: auto",
    )
    parser.add_argument(
        "--multimask-output",
        action="store_true",
        help="Ask SAM 2 to return multiple candidate masks per prompt round.",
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


def load_rgb_image(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.array(image)


def load_prompt_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict) or not isinstance(cfg.get("objects"), list):
        raise ValueError("Prompt config must be a JSON object with an 'objects' list.")
    return cfg


def safe_name(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip()).strip("._")
    return cleaned or fallback


def round_prompts_to_arrays(round_cfg: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    point_coords = None
    point_labels = None
    if "points" in round_cfg and round_cfg["points"] is not None:
        points = np.asarray(round_cfg["points"], dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Each 'points' entry must have shape Nx3: [[x, y, label], ...].")
        labels = points[:, 2].astype(np.int32)
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Point labels must be 1 (positive) or 0 (negative).")
        point_coords = points[:, :2].astype(np.float32)
        point_labels = labels

    box = None
    if "box" in round_cfg and round_cfg["box"] is not None:
        box = np.asarray(round_cfg["box"], dtype=np.float32)
        if box.shape != (4,):
            raise ValueError("'box' must be [x1, y1, x2, y2].")

    if point_coords is None and box is None:
        raise ValueError("Each prompt round must contain at least 'points' or 'box'.")
    return point_coords, point_labels, box


def mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(bool).astype(np.uint8) * 255)


def save_mask(mask: np.ndarray, path: Path) -> None:
    Image.fromarray(mask_to_uint8(mask), mode="L").save(path)


def make_overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (30, 144, 255), alpha: float = 0.55) -> Image.Image:
    base = image.astype(np.float32).copy()
    mask_bool = mask.astype(bool)
    overlay_color = np.asarray(color, dtype=np.float32)
    base[mask_bool] = (1.0 - alpha) * base[mask_bool] + alpha * overlay_color

    # Add a simple boundary highlight without requiring scipy/opencv.
    padded = np.pad(mask_bool, 1, mode="constant", constant_values=False)
    center = padded[1:-1, 1:-1]
    eroded = center.copy()
    eroded &= padded[:-2, 1:-1]
    eroded &= padded[2:, 1:-1]
    eroded &= padded[1:-1, :-2]
    eroded &= padded[1:-1, 2:]
    boundary = mask_bool & ~eroded
    base[boundary] = np.asarray((255, 255, 255), dtype=np.float32)

    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")


def save_cutout(image: np.ndarray, mask: np.ndarray, path: Path) -> None:
    alpha = mask_to_uint8(mask)
    rgba = np.dstack([image, alpha])
    Image.fromarray(rgba, mode="RGBA").save(path)


def draw_prompt_annotations(image: np.ndarray, object_cfg: dict[str, Any]) -> Image.Image:
    annotated = Image.fromarray(image, mode="RGB").copy()
    draw = ImageDraw.Draw(annotated)
    rounds = object_cfg.get("rounds", [])
    for round_idx, round_cfg in enumerate(rounds, start=1):
        if not isinstance(round_cfg, dict):
            continue
        if round_cfg.get("box") is not None:
            box = [float(v) for v in round_cfg["box"]]
            draw.rectangle(box, outline=(255, 215, 0), width=6)
            draw.text((box[0] + 4, max(0, box[1] - 22)), f"box r{round_idx}", fill=(255, 215, 0))
        for point in round_cfg.get("points") or []:
            if len(point) != 3:
                continue
            x, y, label = float(point[0]), float(point[1]), int(point[2])
            color = (0, 255, 0) if label == 1 else (255, 0, 0)
            radius = 14
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=(255, 255, 255), width=4)
            draw.text((x + radius + 4, max(0, y - radius)), f"{'+' if label == 1 else '-'} r{round_idx}", fill=color)
    return annotated


def image_on_checkerboard(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGBA")
    tile = 24
    bg = Image.new("RGBA", image.size, (235, 235, 235, 255))
    draw = ImageDraw.Draw(bg)
    for y in range(0, image.height, tile):
        for x in range(0, image.width, tile):
            if (x // tile + y // tile) % 2 == 0:
                draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill=(205, 205, 205, 255))
    return Image.alpha_composite(bg, image).convert("RGB")


def fit_canvas(image: Image.Image, size: tuple[int, int], fill: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, fill)
    offset = ((size[0] - image.width) // 2, (size[1] - image.height) // 2)
    canvas.paste(image, offset)
    return canvas


def make_overview(
    image_np: np.ndarray,
    prompt_objects: list[dict[str, Any]],
    object_summaries: list[dict[str, Any]],
    overview_path: Path,
) -> None:
    cell_size = (420, 280)
    label_h = 28
    row_title_h = 34
    gap = 12
    margin = 16
    columns = ["prompted image", "final_overlay", "final_cutout", "final_mask"]
    row_w = len(columns) * cell_size[0] + (len(columns) - 1) * gap
    row_h = row_title_h + label_h + cell_size[1]
    canvas_w = row_w + 2 * margin
    canvas_h = len(object_summaries) * row_h + (len(object_summaries) - 1) * gap + 2 * margin
    overview = Image.new("RGB", (canvas_w, canvas_h), (248, 248, 248))
    draw = ImageDraw.Draw(overview)

    for row_idx, (object_cfg, summary) in enumerate(zip(prompt_objects, object_summaries)):
        y0 = margin + row_idx * (row_h + gap)
        object_name = str(summary.get("object_name", object_cfg.get("name", f"object_{row_idx + 1}")))
        score = float(summary.get("final_score", 0.0))
        draw.rectangle((margin, y0, margin + row_w, y0 + row_h), outline=(215, 215, 215), width=2)
        draw.text((margin + 8, y0 + 8), f"{object_name} | score={score:.4f}", fill=(0, 0, 0))

        object_dir = Path(summary["output_subdir"])
        cells = [
            draw_prompt_annotations(image_np, object_cfg),
            Image.open(object_dir / "final_overlay.png").convert("RGB"),
            image_on_checkerboard(object_dir / "final_cutout.png"),
            Image.open(object_dir / "final_mask.png").convert("L").convert("RGB"),
        ]
        for col_idx, (col_name, cell_img) in enumerate(zip(columns, cells)):
            x0 = margin + col_idx * (cell_size[0] + gap)
            label_y = y0 + row_title_h
            draw.rectangle((x0, label_y, x0 + cell_size[0], label_y + label_h), fill=(235, 235, 235))
            draw.text((x0 + 8, label_y + 7), col_name, fill=(0, 0, 0))
            overview.paste(fit_canvas(cell_img, cell_size), (x0, label_y + label_h))

    overview_path.parent.mkdir(parents=True, exist_ok=True)
    overview.save(overview_path)


def best_index(scores: np.ndarray) -> int:
    if scores.size == 0:
        raise ValueError("SAM 2 returned no scores for this prompt.")
    return int(np.argmax(scores))


def run_object(
    predictor: SAM2ImagePredictor,
    image_np: np.ndarray,
    object_cfg: dict[str, Any],
    object_dir: Path,
    multimask_output: bool,
) -> dict[str, Any]:
    object_dir.mkdir(parents=True, exist_ok=True)
    rounds = object_cfg.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError(f"Object {object_cfg.get('name', '<unnamed>')} must have a non-empty 'rounds' list.")

    mask_input = None
    round_summaries: list[dict[str, Any]] = []
    final_mask = None
    final_low_res_mask = None
    final_score = None

    for round_idx, round_cfg in enumerate(rounds, start=1):
        if not isinstance(round_cfg, dict):
            raise ValueError(f"Round {round_idx} must be a JSON object.")
        point_coords, point_labels, box = round_prompts_to_arrays(round_cfg)
        masks, scores, low_res_masks = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=box,
            mask_input=mask_input,
            multimask_output=multimask_output,
        )
        selected = best_index(scores)
        selected_mask = masks[selected].astype(bool)
        selected_low_res = low_res_masks[selected : selected + 1]
        selected_score = float(scores[selected])

        round_prefix = f"round_{round_idx:02d}"
        save_mask(selected_mask, object_dir / f"{round_prefix}_mask.png")
        make_overlay(image_np, selected_mask).save(object_dir / f"{round_prefix}_overlay.png")

        round_summaries.append(
            {
                "round": round_idx,
                "points": round_cfg.get("points"),
                "box": round_cfg.get("box"),
                "num_candidates": int(len(scores)),
                "scores": [float(s) for s in scores.tolist()],
                "selected_index": selected,
                "selected_score": selected_score,
                "mask_area_pixels": int(selected_mask.sum()),
                "used_previous_mask_input": mask_input is not None,
            }
        )
        mask_input = selected_low_res
        final_mask = selected_mask
        final_low_res_mask = selected_low_res
        final_score = selected_score

    assert final_mask is not None and final_low_res_mask is not None and final_score is not None
    save_mask(final_mask, object_dir / "final_mask.png")
    make_overlay(image_np, final_mask).save(object_dir / "final_overlay.png")
    save_cutout(image_np, final_mask, object_dir / "final_cutout.png")

    summary = {
        "object_name": object_cfg.get("name"),
        "num_rounds": len(rounds),
        "final_score": final_score,
        "final_mask_area_pixels": int(final_mask.sum()),
        "final_low_res_mask_shape": list(final_low_res_mask.shape),
        "rounds": round_summaries,
        "outputs": {
            "final_mask": "final_mask.png",
            "final_overlay": "final_overlay.png",
            "final_cutout": "final_cutout.png",
        },
    }
    with (object_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    config_path = Path(args.config)
    output_root = Path(args.output_dir)
    device = resolve_device(args.device)

    image_np = load_rgb_image(image_path)
    prompt_cfg = load_prompt_config(config_path)

    sam_model = build_sam2(args.model_cfg, args.checkpoint, device=device)
    predictor = SAM2ImagePredictor(sam_model)

    image_out_dir = output_root / image_path.stem
    image_out_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode(), autocast_context(device):
        predictor.set_image(image_np)
        object_summaries = []
        used_names: set[str] = set()
        for idx, object_cfg in enumerate(prompt_cfg["objects"], start=1):
            if not isinstance(object_cfg, dict):
                raise ValueError(f"Object entry {idx} must be a JSON object.")
            raw_name = object_cfg.get("name", f"object_{idx}")
            obj_name = safe_name(raw_name, f"object_{idx}")
            if obj_name in used_names:
                obj_name = f"{obj_name}_{idx}"
            used_names.add(obj_name)
            summary = run_object(
                predictor=predictor,
                image_np=image_np,
                object_cfg={**object_cfg, "name": raw_name},
                object_dir=image_out_dir / obj_name,
                multimask_output=args.multimask_output,
            )
            summary["output_subdir"] = str((image_out_dir / obj_name).as_posix())
            object_summaries.append(summary)

    top_summary = {
        "image": str(image_path),
        "image_size_hw": [int(image_np.shape[0]), int(image_np.shape[1])],
        "device": device,
        "checkpoint": args.checkpoint,
        "model_cfg": args.model_cfg,
        "multimask_output": bool(args.multimask_output),
        "objects": object_summaries,
    }
    with (image_out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(top_summary, f, indent=2, ensure_ascii=False)

    overview_path = image_out_dir / f"{image_path.stem}_result_overview.png"
    make_overview(image_np, prompt_cfg["objects"], object_summaries, overview_path)

    print(f"Saved outputs to {image_out_dir}")
    print(f"Saved overview to {overview_path}")


if __name__ == "__main__":
    main()
