import os
import json
import time
import gc
import logging
import argparse
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from qwen_vl_utils import smart_resize

from generate_sharegpt4v_box_feature_dataset import (
    set_seed,
    load_qwen_hf_model,
    resolve_lora_path,
    load_sharegpt_samples,
    load_split_annotations,
    build_image_lookup_from_coco,
    group_sharegpt_samples_by_image,
    build_prompt_instances_for_dataset,
    generate_with_hidden_states,
    extract_box_feature_records,
    discover_dataset_dirs,
    sanitize_path_component,
    _uses_smart_resize,
)
from train_box_value_head import ValueHeadMLP
from evaluate_sharegpt4v_logprob import merge_boxes_for_image, convert_raw_boxes_to_coco_format
from utils.qwen_eval_utils import MIN_PIXELS, MAX_PIXELS, parse_qwen_response


logger = logging.getLogger(__name__)


def _model_name_for_outputs(base_model_path: str, lora_model_path_root: Optional[str]) -> str:
    if lora_model_path_root:
        return sanitize_path_component(os.path.basename(os.path.normpath(lora_model_path_root)))
    return sanitize_path_component(os.path.basename(os.path.normpath(base_model_path)))


def discover_eval_dataset_dirs(data_dir: str, dataset_filter: Optional[List[str]] = None) -> List[str]:
    allow = set(dataset_filter) if dataset_filter else None
    out = []
    for path in discover_dataset_dirs(data_dir):
        name = os.path.basename(path)
        if allow is not None and name not in allow:
            continue
        if os.path.isdir(os.path.join(path, "test")):
            out.append(path)
    return out


def load_value_head_bundle(
    *,
    value_head_root: str,
    dataset_name: str,
    feature_mode: str,
    device: torch.device,
) -> Dict[str, Any]:
    dataset_dir = os.path.join(value_head_root, dataset_name)
    best_path = os.path.join(dataset_dir, "best.pt")
    norm_stats_path = os.path.join(dataset_dir, "norm_stats.pt")
    if not os.path.isfile(best_path):
        raise FileNotFoundError(f"Missing value-head checkpoint for dataset={dataset_name}: {best_path}")
    if not os.path.isfile(norm_stats_path):
        raise FileNotFoundError(f"Missing normalization stats for dataset={dataset_name}: {norm_stats_path}")

    checkpoint = torch.load(best_path, map_location="cpu")
    norm_stats = torch.load(norm_stats_path, map_location="cpu")

    ckpt_mode = checkpoint.get("feature_mode", feature_mode)
    norm_mode = norm_stats.get("feature_mode", feature_mode)
    if ckpt_mode != feature_mode:
        raise ValueError(f"Checkpoint feature_mode={ckpt_mode} does not match requested feature_mode={feature_mode}")
    if norm_mode != feature_mode:
        raise ValueError(f"Norm stats feature_mode={norm_mode} does not match requested feature_mode={feature_mode}")

    input_dim = int(checkpoint["input_dim"])
    hidden_dim = int(checkpoint.get("hidden_dim", 1024))
    dropout = float(checkpoint.get("dropout", 0.1))
    model = ValueHeadMLP(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    mean = norm_stats["mean"].float()
    std = norm_stats["std"].float()
    hidden_size = norm_stats.get("hidden_size", checkpoint.get("hidden_size", None))
    stack_max_tokens = norm_stats.get("stack_max_tokens", checkpoint.get("stack_max_tokens", None))

    return {
        "dataset_dir": dataset_dir,
        "best_path": best_path,
        "norm_stats_path": norm_stats_path,
        "model": model,
        "input_dim": input_dim,
        "feature_mode": feature_mode,
        "mean": mean,
        "std": std,
        "hidden_size": int(hidden_size) if hidden_size is not None else None,
        "stack_max_tokens": int(stack_max_tokens) if stack_max_tokens is not None else None,
        "checkpoint": checkpoint,
        "norm_stats": norm_stats,
    }


def _build_value_head_inputs(
    records: List[Dict[str, Any]],
    *,
    scorer: Dict[str, Any],
) -> torch.Tensor:
    feature_mode = scorer["feature_mode"]
    mean = scorer["mean"]
    std = scorer["std"]

    if feature_mode == "coord_mean":
        features = torch.stack([rec["coord_features"] for rec in records], dim=0).float()
        n = int(features.shape[0])
        flat = features.reshape(n, -1)
        model_inputs = (flat - mean) / std
    elif feature_mode == "token_stack":
        features = torch.stack([rec["token_stack_features"] for rec in records], dim=0).float()
        token_mask = torch.stack([rec["token_stack_mask"] for rec in records], dim=0).float()
        n, _, h = features.shape
        hidden_size = scorer["hidden_size"]
        if hidden_size is None:
            hidden_size = h
        flat = features.reshape(n, -1)
        normalized = (flat - mean) / std
        expanded_mask = token_mask.repeat_interleave(int(hidden_size), dim=1)
        normalized = normalized * expanded_mask
        model_inputs = torch.cat([normalized, token_mask], dim=1)
    else:
        raise ValueError(f"Unsupported feature_mode={feature_mode}")

    if int(model_inputs.shape[1]) != int(scorer["input_dim"]):
        raise ValueError(
            f"Value-head input dimension mismatch: built {tuple(model_inputs.shape)} "
            f"but checkpoint expects input_dim={scorer['input_dim']}"
        )
    return model_inputs


def predict_box_scores(
    records: List[Dict[str, Any]],
    *,
    scorer: Dict[str, Any],
    device: torch.device,
) -> List[float]:
    if not records:
        return []
    model_inputs = _build_value_head_inputs(records, scorer=scorer)
    with torch.no_grad():
        preds = scorer["model"](model_inputs.to(device, non_blocking=True)).detach().cpu().float()
    return [float(x) for x in preds.tolist()]


def write_dataset_summary(
    *,
    output_dir: str,
    dataset_name: str,
    eval_mode: str,
    feature_mode: str,
    base_model_path: str,
    lora_path: Optional[str],
    value_head_best_path: str,
    value_head_norm_stats_path: str,
    sharegpt_path: str,
    annotation_path: str,
    num_prompt_instances: int,
    num_parsed_boxes: int,
    num_scored_boxes: int,
    num_final_annotations: int,
) -> str:
    summary = {
        "dataset_name": dataset_name,
        "eval_mode": eval_mode,
        "feature_mode": feature_mode,
        "base_model_path": base_model_path,
        "lora_path": lora_path,
        "value_head_best_path": value_head_best_path,
        "value_head_norm_stats_path": value_head_norm_stats_path,
        "sharegpt_path": sharegpt_path,
        "annotation_path": annotation_path,
        "num_prompt_instances": int(num_prompt_instances),
        "num_parsed_boxes": int(num_parsed_boxes),
        "num_scored_boxes": int(num_scored_boxes),
        "num_final_annotations": int(num_final_annotations),
    }
    path = os.path.join(output_dir, f"summary_{dataset_name}.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    return path


def process_dataset(
    *,
    dataset_dir: str,
    dataset_name: str,
    sharegpt_root: str,
    eval_mode: str,
    model,
    processor,
    model_name_for_resize: str,
    scorer: Dict[str, Any],
    results_dir: str,
    base_model_path: str,
    lora_path: Optional[str],
    debug_alignment: bool,
    debug_alignment_state: Optional[Dict[str, int]],
) -> Tuple[str, Dict[str, Any]]:
    split = "test"
    split_folder = os.path.join(dataset_dir, split)
    annotations, annotation_path = load_split_annotations(dataset_dir, split)
    all_images = annotations.get("images", [])
    categories = annotations.get("categories", [])
    categories_dict = {int(cat["id"]): str(cat["name"]) for cat in categories}

    samples, sharegpt_path = load_sharegpt_samples(sharegpt_root, dataset_name, split, eval_mode)
    image_lookup = build_image_lookup_from_coco(split_folder, all_images)
    grouped = group_sharegpt_samples_by_image(samples, image_lookup, split)
    instances = build_prompt_instances_for_dataset(grouped, split_folder, model_name_for_resize)

    logger.info("[DATASET] dataset=%s eval_mode=%s prompts=%d", dataset_name, eval_mode, len(instances))
    logger.info("[DATASET] sharegpt_file=%s", sharegpt_path)

    raw_boxes_by_image: Dict[int, List[List[Dict[str, Any]]]] = defaultdict(list)
    num_parsed_boxes = 0
    num_scored_boxes = 0
    failed_prompts = 0
    t0 = time.perf_counter()

    for instance in tqdm(instances, desc=f"Scoring {dataset_name}", unit="prompt"):
        try:
            instance["dataset_name"] = dataset_name
            generation = generate_with_hidden_states(messages=instance["messages"], model=model, processor=processor)
            parsed_boxes = parse_qwen_response(generation["output_text"], logger)
            if not isinstance(parsed_boxes, list):
                parsed_boxes = []
            num_parsed_boxes += len(parsed_boxes)
            records = extract_box_feature_records(
                output_text=generation["output_text"],
                parsed_boxes=parsed_boxes,
                token_strs=generation["generated_token_strs"],
                hidden_states=generation["generated_last_hidden_states"],
                instance=instance,
                categories_dict=categories_dict,
                feature_mode=scorer["feature_mode"],
                stack_max_tokens=scorer["stack_max_tokens"] or 14,
                debug_alignment=debug_alignment,
                debug_alignment_state=debug_alignment_state,
            )
            scores = predict_box_scores(records, scorer=scorer, device=next(scorer["model"].parameters()).device)
            prompt_boxes: List[Dict[str, Any]] = []
            for record, score in zip(records, scores):
                pred_category_id = record.get("pred_category_id", None)
                pred_label_text = record["pred_label_text"]
                if pred_category_id is not None and int(pred_category_id) in categories_dict:
                    pred_label_text = categories_dict[int(pred_category_id)]
                prompt_boxes.append(
                    {
                        "bbox_2d": record["pred_bbox_input_xyxy"],
                        "label": pred_label_text,
                        "confidence": float(score),
                        "image_id": int(record["image_id"]),
                        "prompt_id": int(record["prompt_id"]),
                        "box_index": int(record["box_index"]),
                    }
                )
            raw_boxes_by_image[int(instance["image_id"])].append(prompt_boxes)
            num_scored_boxes += len(prompt_boxes)
        except Exception as e:
            failed_prompts += 1
            logger.exception("Failed on dataset=%s prompt_id=%s: %s", dataset_name, instance.get("prompt_id"), e)

    merged_raw_boxes_by_image: Dict[int, List[Dict[str, Any]]] = {}
    for image_id, box_lists in raw_boxes_by_image.items():
        merged_raw_boxes_by_image[image_id] = merge_boxes_for_image(box_lists, dedup_decimals=1)

    results_map = {}
    for image_id, bundle in grouped.items():
        image_info = bundle["image_info"]
        merged_raw = merged_raw_boxes_by_image.get(int(image_id), [])
        input_height = 1000
        input_width = 1000
        if _uses_smart_resize(model_name_for_resize):
            input_height, input_width = smart_resize(
                int(image_info["height"]),
                int(image_info["width"]),
                min_pixels=MIN_PIXELS,
                max_pixels=MAX_PIXELS,
            )
        coco_anns = convert_raw_boxes_to_coco_format(
            raw_boxes=merged_raw,
            image_id=int(image_id),
            original_width=int(image_info["width"]),
            original_height=int(image_info["height"]),
            input_width=int(input_width),
            input_height=int(input_height),
            categories_dict=categories_dict,
        )
        results_map[int(image_id)] = coco_anns

    final_results_list: List[Dict[str, Any]] = []
    for ann_list in results_map.values():
        if ann_list:
            final_results_list.extend(ann_list)

    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"predictions_{dataset_name}.json")
    with open(results_file, "w") as f:
        json.dump(final_results_list, f, indent=2)

    summary_path = write_dataset_summary(
        output_dir=results_dir,
        dataset_name=dataset_name,
        eval_mode=eval_mode,
        feature_mode=scorer["feature_mode"],
        base_model_path=base_model_path,
        lora_path=lora_path,
        value_head_best_path=scorer["best_path"],
        value_head_norm_stats_path=scorer["norm_stats_path"],
        sharegpt_path=sharegpt_path,
        annotation_path=annotation_path,
        num_prompt_instances=len(instances),
        num_parsed_boxes=num_parsed_boxes,
        num_scored_boxes=num_scored_boxes,
        num_final_annotations=len(final_results_list),
    )

    logger.info(
        "[RESULT] dataset=%s prompts=%d failed_prompts=%d parsed_boxes=%d scored_boxes=%d final_coco_annotations=%d wall_s=%.4f saved=%s",
        dataset_name,
        len(instances),
        failed_prompts,
        num_parsed_boxes,
        num_scored_boxes,
        len(final_results_list),
        time.perf_counter() - t0,
        results_file,
    )

    return results_file, {
        "dataset_name": dataset_name,
        "results_file": results_file,
        "summary_path": summary_path,
        "num_prompt_instances": len(instances),
        "failed_prompts": failed_prompts,
        "num_parsed_boxes": num_parsed_boxes,
        "num_scored_boxes": num_scored_boxes,
        "num_final_annotations": len(final_results_list),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HF ShareGPT4V evaluation with value-head scoring.")
    parser.add_argument("--sharegpt_root", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--lora_model_path_root", type=str, default=None)
    parser.add_argument("--lora_checkpoint", type=str, default=None)
    parser.add_argument(
        "--eval_mode",
        type=str,
        default="by_image_with_description",
        choices=[
            "by_class_label_only",
            "by_class_with_description",
            "by_image_label_only",
            "by_image_with_description",
        ],
    )
    parser.add_argument("--value_head_root", type=str, required=True)
    parser.add_argument("--feature_mode", type=str, default="coord_mean", choices=["coord_mean", "token_stack"])
    parser.add_argument("--save_dir", type=str, default="./results")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--debug_alignment", action="store_true")
    parser.add_argument("--debug_alignment_limit", type=int, default=10)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = _model_name_for_outputs(args.base_model_path, args.lora_model_path_root)
    model_name_for_resize = args.base_model_path
    logger.info("Base model path: %s", args.base_model_path)
    logger.info("LoRA root: %s", args.lora_model_path_root)
    logger.info("Value head root: %s", args.value_head_root)
    logger.info("Feature mode: %s", args.feature_mode)
    logger.info("Device: %s", device)

    dataset_dirs = discover_eval_dataset_dirs(args.data_dir, args.datasets)
    if not dataset_dirs:
        raise FileNotFoundError(f"No dataset directories with a test split found under {args.data_dir}")
    logger.info("Selected datasets: %s", [os.path.basename(d) for d in dataset_dirs])

    save_root = os.path.join(args.save_dir, model_name)
    run_name = f"{model_name}_{args.eval_mode}_hf_value_head_{args.feature_mode}"
    output_dir_root = os.path.join(save_root, "results", sanitize_path_component(run_name))
    os.makedirs(output_dir_root, exist_ok=True)

    debug_alignment_state = {"remaining": int(args.debug_alignment_limit)}
    summaries = []
    for dataset_dir in dataset_dirs:
        dataset_name = os.path.basename(dataset_dir)
        predictions_file = os.path.join(output_dir_root, f"predictions_{dataset_name}.json")
        if os.path.exists(predictions_file):
            logger.info("Skipping dataset=%s because predictions already exist: %s", dataset_name, predictions_file)
            continue

        lora_path = None
        if args.lora_model_path_root:
            lora_path = resolve_lora_path(
                lora_model_path_root=args.lora_model_path_root,
                dataset_name=dataset_name,
                eval_mode=args.eval_mode,
                lora_checkpoint=args.lora_checkpoint,
            )

        logger.info("[LOAD] dataset=%s lora_path=%s", dataset_name, lora_path)
        model, processor = load_qwen_hf_model(args.base_model_path, lora_path=lora_path)
        scorer = load_value_head_bundle(
            value_head_root=args.value_head_root,
            dataset_name=dataset_name,
            feature_mode=args.feature_mode,
            device=device,
        )
        logger.info(
            "[LOAD] dataset=%s value_head=%s input_dim=%d",
            dataset_name,
            scorer["best_path"],
            scorer["input_dim"],
        )

        _, summary = process_dataset(
            dataset_dir=dataset_dir,
            dataset_name=dataset_name,
            sharegpt_root=args.sharegpt_root,
            eval_mode=args.eval_mode,
            model=model,
            processor=processor,
            model_name_for_resize=model_name_for_resize,
            scorer=scorer,
            results_dir=output_dir_root,
            base_model_path=args.base_model_path,
            lora_path=lora_path,
            debug_alignment=args.debug_alignment,
            debug_alignment_state=debug_alignment_state,
        )
        summaries.append(summary)

        del scorer
        del model
        del processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    run_summary_path = os.path.join(output_dir_root, "run_summary.json")
    with open(run_summary_path, "w") as f:
        json.dump(
            {
                "base_model_path": args.base_model_path,
                "lora_model_path_root": args.lora_model_path_root,
                "lora_checkpoint": args.lora_checkpoint,
                "value_head_root": args.value_head_root,
                "feature_mode": args.feature_mode,
                "eval_mode": args.eval_mode,
                "datasets": summaries,
            },
            f,
            indent=2,
        )
    logger.info("Completed Stage 3 value-head inference. output_dir=%s", output_dir_root)


if __name__ == "__main__":
    main()
