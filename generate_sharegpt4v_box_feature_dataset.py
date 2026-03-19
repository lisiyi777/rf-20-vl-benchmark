import os
import sys
import re
import json
import glob
import time
import math
import random
import logging
import argparse
import gc
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info, smart_resize

from utils.qwen_eval_utils import MIN_PIXELS, MAX_PIXELS, SYSTEM_PROMPT, parse_qwen_response


logger = logging.getLogger(__name__)

_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")

EVAL_MODE_TO_FILENAME = {
    "by_class_label_only": "by_class_label_only.json",
    "by_class_with_description": "by_class_with_description.json",
    "by_image_label_only": "by_image_label_only.json",
    "by_image_with_description": "by_image_with_description.json",
}

EVAL_MODE_TO_LORA_SUBDIR = {
    "by_class_label_only": "single_class",
    "by_class_with_description": "single_instruction",
    "by_image_label_only": "multi_class",
    "by_image_with_description": "multi_instruction",
}


def set_seed(seed: int = 100) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_cuda_visible_devices(raw: Optional[str]) -> Optional[List[str]]:
    if raw is None:
        return None
    raw = str(raw).strip()
    if not raw:
        return []
    return [p.strip() for p in raw.split(",") if p.strip() != ""]


def _visible_gpu_ids_from_env_or_torch() -> List[str]:
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        ids = _parse_cuda_visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES"))
        return ids if ids is not None else []
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return [str(i) for i in range(n)]


def _get_worker_rank_and_world() -> Tuple[int, int]:
    try:
        rank = int(os.environ.get("EVAL_WORKER_RANK", "-1"))
    except Exception:
        rank = -1
    try:
        world = int(os.environ.get("EVAL_NUM_WORKERS", "1"))
    except Exception:
        world = 1
    if world <= 0:
        world = 1
    return rank, world


def _is_worker_process() -> bool:
    rank, _ = _get_worker_rank_and_world()
    return rank >= 0


def _args_without_auto_parallel(argv: List[str]) -> List[str]:
    out = []
    for a in argv:
        if a == "--parallel":
            continue
        out.append(a)
    return out


def _spawn_auto_parallel_workers(script_path: str, child_args: List[str], visible_gpu_ids: List[str]) -> None:
    import subprocess

    n = len(visible_gpu_ids)
    if n <= 0:
        raise RuntimeError("No visible GPUs detected; cannot use --parallel.")

    procs = []
    for rank, gpu_id in enumerate(visible_gpu_ids):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["EVAL_WORKER_RANK"] = str(rank)
        env["EVAL_NUM_WORKERS"] = str(n)
        cmd = [sys.executable, script_path] + list(child_args)
        procs.append((rank, gpu_id, subprocess.Popen(cmd, env=env)))

    exit_codes = {}
    for rank, gpu_id, proc in procs:
        code = proc.wait()
        exit_codes[rank] = code
        if code != 0:
            logger.error(f"[parallel] worker rank={rank} gpu_id={gpu_id} exited with code={code}")

    if any(code != 0 for code in exit_codes.values()):
        raise SystemExit(1)


def _uses_smart_resize(model_name: str) -> bool:
    name = str(model_name).lower()
    return ("qwen2_5vl" in name) or ("qwen2.5" in name and "vl" in name) or ("qwen2_5" in name and "vl" in name)


def load_qwen_hf_model(model_path: str, lora_path: Optional[str] = None):
    def _pick_attn_impl() -> str:
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except Exception:
            return "sdpa"

    attn_impl = _pick_attn_impl()
    lower = model_path.lower()
    if ("qwen2_5vl" in lower) or ("qwen2.5" in lower and "vl" in lower) or ("qwen2_5" in lower and "vl" in lower):
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="auto",
        )
    elif ("qwen3vl" in lower) or ("qwen3" in lower and "vl" in lower):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_impl,
            device_map="auto",
        )
    else:
        raise ValueError(f"Unsupported model path for local HF Qwen VL loading: {model_path}")

    if lora_path is not None:
        try:
            from peft import PeftModel
        except Exception as e:
            raise RuntimeError(
                "LoRA loading requires the `peft` package in the current environment."
            ) from e
        if not os.path.isdir(lora_path):
            raise FileNotFoundError(f"LoRA adapter directory does not exist: {lora_path}")
        model = PeftModel.from_pretrained(model, lora_path, is_trainable=False)

    model.eval()
    processor = AutoProcessor.from_pretrained(model_path)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    processor.tokenizer = tokenizer
    return model, processor


def resolve_lora_path(
    *,
    lora_model_path_root: str,
    dataset_name: str,
    eval_mode: str,
    lora_checkpoint: Optional[str],
) -> str:
    lora_subdir = EVAL_MODE_TO_LORA_SUBDIR[eval_mode]
    candidate_lora_path = os.path.join(lora_model_path_root, dataset_name, lora_subdir)
    if not os.path.isdir(candidate_lora_path):
        raise FileNotFoundError(f"No LoRA adapter found for dataset={dataset_name}: {candidate_lora_path}")
    lora_path = (
        os.path.join(candidate_lora_path, lora_checkpoint.lstrip("/"))
        if lora_checkpoint else candidate_lora_path
    )
    if not os.path.isdir(lora_path):
        raise FileNotFoundError(f"Resolved LoRA path does not exist: {lora_path}")
    return lora_path


def get_sharegpt_split_file(sharegpt_root: str, dataset_name: str, split: str, eval_mode: str) -> str:
    if eval_mode not in EVAL_MODE_TO_FILENAME:
        raise ValueError(f"Unknown eval_mode={eval_mode}")
    path = os.path.join(
        os.path.expanduser(sharegpt_root),
        dataset_name,
        split,
        EVAL_MODE_TO_FILENAME[eval_mode],
    )
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"ShareGPT file not found for dataset={dataset_name}, split={split}, eval_mode={eval_mode}: {path}"
        )
    return path


def load_sharegpt_samples(sharegpt_root: str, dataset_name: str, split: str, eval_mode: str) -> Tuple[List[Dict[str, Any]], str]:
    path = get_sharegpt_split_file(sharegpt_root, dataset_name, split, eval_mode)
    with open(path, "r") as f:
        samples = json.load(f)
    if not isinstance(samples, list):
        raise ValueError(f"Expected a list of ShareGPT samples in {path}, got {type(samples)}")
    return samples, path


def extract_user_prompt_text_from_sharegpt(sample: Dict[str, Any]) -> str:
    messages = sample.get("messages", None)
    if not isinstance(messages, list):
        raise ValueError("ShareGPT sample missing valid 'messages' list.")
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if not isinstance(content, str):
            raise ValueError("User message content is not a string.")
        content = re.sub(r"^\s*<image>\s*", "", content, count=1)
        return content.strip()
    raise ValueError("No user message found in ShareGPT sample.")


def extract_image_path_from_sharegpt(sample: Dict[str, Any]) -> str:
    images = sample.get("images", None)
    if not isinstance(images, list) or len(images) == 0:
        raise ValueError("ShareGPT sample missing valid 'images' list.")
    image_path = images[0]
    if not isinstance(image_path, str):
        raise ValueError("ShareGPT sample image path is not a string.")
    return image_path


def _normalize_path_for_match(path_str: str) -> str:
    return os.path.normpath(path_str).replace("\\", "/")


def build_image_lookup_from_coco(split_folder: str, images: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_abs = {}
    by_rel = {}
    by_name = defaultdict(list)
    for img in images:
        file_name = img["file_name"]
        abs_path = os.path.join(split_folder, file_name)
        by_abs[_normalize_path_for_match(abs_path)] = img
        by_rel[_normalize_path_for_match(file_name)] = img
        by_name[os.path.basename(file_name)].append(img)
    return {"by_abs": by_abs, "by_rel": by_rel, "by_name": by_name}


def match_sharegpt_sample_to_coco_image(sample: Dict[str, Any], image_lookup: Dict[str, Any], split_name: str) -> Dict[str, Any]:
    raw_path = extract_image_path_from_sharegpt(sample)
    norm_path = _normalize_path_for_match(raw_path)
    basename = os.path.basename(norm_path)

    if norm_path in image_lookup["by_abs"]:
        return image_lookup["by_abs"][norm_path]
    if norm_path in image_lookup["by_rel"]:
        return image_lookup["by_rel"][norm_path]

    candidates = image_lookup["by_name"].get(basename, [])
    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        f"Could not uniquely match ShareGPT sample image path '{raw_path}' to COCO {split_name} image."
    )


def group_sharegpt_samples_by_image(samples: List[Dict[str, Any]], image_lookup: Dict[str, Any], split_name: str) -> Dict[int, Dict[str, Any]]:
    grouped: Dict[int, Dict[str, Any]] = {}
    for sample in samples:
        image_info = match_sharegpt_sample_to_coco_image(sample, image_lookup, split_name)
        image_id = image_info["id"]
        if image_id not in grouped:
            grouped[image_id] = {"image_info": image_info, "samples": []}
        grouped[image_id]["samples"].append(sample)
    return grouped


def build_messages_from_sharegpt_sample(sample: Dict[str, Any], actual_image_path: str) -> List[Dict[str, Any]]:
    user_text = extract_user_prompt_text_from_sharegpt(sample)

    final_messages = []
    if SYSTEM_PROMPT:
        final_messages.append(
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            }
        )

    final_messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "min_pixels": MIN_PIXELS,
                    "max_pixels": MAX_PIXELS,
                    "image": actual_image_path,
                },
                {"type": "text", "text": user_text},
            ],
            "temperature": 0.0,
        }
    )
    return final_messages


def build_prompt_instances_for_dataset(
    grouped_samples_by_image: Dict[int, Dict[str, Any]],
    split_folder: str,
    model_name: str,
) -> List[Dict[str, Any]]:
    instances: List[Dict[str, Any]] = []
    prompt_id = 0

    for image_id, bundle in grouped_samples_by_image.items():
        image_info = bundle["image_info"]
        file_name = image_info["file_name"]
        height = image_info["height"]
        width = image_info["width"]

        image_path = os.path.join(split_folder, file_name)
        if not os.path.exists(image_path):
            matches = glob.glob(os.path.join(split_folder, "**", file_name), recursive=True)
            if not matches:
                raise FileNotFoundError(f"Could not locate image file for {file_name} under {split_folder}")
            image_path = matches[0]

        input_height = 1000
        input_width = 1000
        if _uses_smart_resize(model_name):
            input_height, input_width = smart_resize(height, width, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)

        for sample in bundle["samples"]:
            instances.append(
                {
                    "prompt_id": prompt_id,
                    "image_id": image_id,
                    "file_name": file_name,
                    "image_path": image_path,
                    "orig_width": width,
                    "orig_height": height,
                    "input_width": input_width,
                    "input_height": input_height,
                    "messages": build_messages_from_sharegpt_sample(sample=sample, actual_image_path=image_path),
                    "sample": sample,
                }
            )
            prompt_id += 1

    return instances


def load_split_annotations(dataset_dir: str, split: str) -> Tuple[Dict[str, Any], str]:
    split_folder = os.path.join(dataset_dir, split)
    annotation_files = glob.glob(os.path.join(split_folder, "*_annotations.coco.json"))
    if not annotation_files:
        raise FileNotFoundError(f"No {split} annotation file found in {split_folder}")
    ann_path = annotation_files[0]
    with open(ann_path, "r") as f:
        annotations = json.load(f)
    return annotations, ann_path


def build_gt_by_image(annotations: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    categories = annotations.get("categories", [])
    category_id_to_name = {int(cat["id"]): str(cat["name"]) for cat in categories}
    gt_by_image: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    for ann in annotations.get("annotations", []):
        bbox = ann.get("bbox", None)
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = bbox
        try:
            x = float(x)
            y = float(y)
            w = float(w)
            h = float(h)
        except Exception:
            continue
        if w <= 0 or h <= 0:
            continue
        gt_by_image[int(ann["image_id"])].append(
            {
                "gt_index": int(ann.get("id", len(gt_by_image[int(ann["image_id"])]))),
                "category_id": int(ann["category_id"]),
                "label": category_id_to_name.get(int(ann["category_id"]), "unknown"),
                "bbox_orig_xyxy": [x, y, x + w, y + h],
            }
        )
    return gt_by_image


def _build_token_char_spans(token_strs: List[str]) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    cur = 0
    for s in token_strs:
        n = len(s)
        spans.append((cur, cur + n))
        cur += n
    return spans


def _find_matching_bracket(text: str, open_bracket_idx: int) -> Optional[int]:
    if open_bracket_idx < 0 or open_bracket_idx >= len(text) or text[open_bracket_idx] != "[":
        return None
    depth = 0
    for i in range(open_bracket_idx, len(text)):
        c = text[i]
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                return i
    return None


def _find_next_bbox_2d_span(text: str, start_idx: int) -> Optional[Tuple[int, int, int, int]]:
    m = re.search(r'("?\s*bbox_2d\s*"?\s*:\s*)\[', text[start_idx:], flags=re.IGNORECASE)
    if not m:
        return None
    match_start = start_idx + m.start()
    bracket_open_idx = start_idx + m.end() - 1
    bracket_close_idx = _find_matching_bracket(text, bracket_open_idx)
    if bracket_close_idx is None:
        return None
    return match_start, bracket_close_idx + 1, bracket_open_idx, bracket_close_idx


def _prepare_token_alignment(output_text: str, token_strs: List[str]) -> Tuple[str, List[Tuple[int, int]]]:
    token_strs = [str(s) for s in token_strs]
    joined = "".join(token_strs)
    text = joined if joined else (output_text or "")
    token_spans = _build_token_char_spans(token_strs)
    return text, token_spans


def _safe_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _normalize_label(label: Any) -> str:
    if label is None:
        return ""
    return str(label).strip().lower()


def map_label_to_category_id(label: Any, categories_dict: Dict[int, str]) -> Optional[int]:
    label_norm = _normalize_label(label)
    if not label_norm:
        return None

    for cat_id, cat_name in categories_dict.items():
        if _normalize_label(cat_name) == label_norm:
            return int(cat_id)
    for cat_id, cat_name in categories_dict.items():
        cat_norm = _normalize_label(cat_name)
        if cat_norm in label_norm or label_norm in cat_norm:
            return int(cat_id)
    return None


def convert_input_bbox_to_original_xyxy(
    bbox_2d: List[Any],
    *,
    original_width: int,
    original_height: int,
    input_width: int,
    input_height: int,
) -> Optional[List[float]]:
    if not isinstance(bbox_2d, (list, tuple)) or len(bbox_2d) != 4:
        return None

    x1, y1, x2, y2 = (_safe_float(v) for v in bbox_2d)
    if None in (x1, y1, x2, y2):
        return None

    x1 = x1 / float(input_width) * float(original_width)
    y1 = y1 / float(input_height) * float(original_height)
    x2 = x2 / float(input_width) * float(original_width)
    y2 = y2 / float(input_height) * float(original_height)

    x1 = max(0.0, min(float(original_width), x1))
    y1 = max(0.0, min(float(original_height), y1))
    x2 = max(0.0, min(float(original_width), x2))
    y2 = max(0.0, min(float(original_height), y2))

    x_min = min(x1, x2)
    y_min = min(y1, y2)
    x_max = max(x1, x2)
    y_max = max(y1, y2)
    if x_max <= x_min or y_max <= y_min:
        return None

    return [x_min, y_min, x_max, y_max]


def generate_with_hidden_states(
    *,
    messages: List[Dict[str, Any]],
    model,
    processor,
) -> Dict[str, Any]:
    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    with torch.no_grad():
        inputs = processor(
            text=[text_input],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        generated_full_ids = model.generate(
            **inputs,
            max_new_tokens=2048,
            do_sample=False,
            use_cache=True,
        )

        generated_token_ids = generated_full_ids[:, prompt_len:]
        output_text = processor.batch_decode(
            generated_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        forward_inputs = dict(inputs)
        forward_inputs["input_ids"] = generated_full_ids
        forward_inputs["attention_mask"] = torch.ones_like(generated_full_ids, device=generated_full_ids.device)

        outputs = model(
            **forward_inputs,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        last_hidden = outputs.hidden_states[-1][:, prompt_len:, :].detach().cpu()[0]

    token_ids_list = generated_token_ids[0].detach().cpu().tolist()
    if token_ids_list:
        try:
            token_strs = processor.tokenizer.batch_decode(
                [[tid] for tid in token_ids_list],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        except Exception:
            token_strs = [
                processor.tokenizer.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                for tid in token_ids_list
            ]
    else:
        token_strs = []

    return {
        "output_text": output_text,
        "generated_token_ids": token_ids_list,
        "generated_token_strs": token_strs,
        "generated_last_hidden_states": last_hidden,
    }


def extract_box_feature_records(
    *,
    output_text: str,
    parsed_boxes: List[Dict[str, Any]],
    token_strs: List[str],
    hidden_states: torch.Tensor,
    instance: Dict[str, Any],
    categories_dict: Dict[int, str],
    feature_mode: str = "coord_mean",
    stack_max_tokens: int = 14,
    debug_alignment: bool = False,
    debug_alignment_state: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    if hidden_states.ndim != 2:
        raise ValueError(f"Expected hidden_states [T, H], got {tuple(hidden_states.shape)}")

    text, token_spans = _prepare_token_alignment(output_text=output_text, token_strs=token_strs)
    n_tok = min(len(token_strs), hidden_states.shape[0])
    hidden_states = hidden_states[:n_tok]
    token_spans = token_spans[:n_tok]

    records: List[Dict[str, Any]] = []
    search_idx = 0
    number_chars = set("0123456789-+.eE")

    for box_idx, box in enumerate(parsed_boxes):
        if not isinstance(box, dict):
            continue
        bbox_2d = box.get("bbox_2d", None)
        if not (isinstance(bbox_2d, (list, tuple)) and len(bbox_2d) >= 4):
            continue

        hit = _find_next_bbox_2d_span(text, search_idx)
        if hit is None:
            continue

        _, match_end, b_open, b_close = hit
        inner = text[b_open + 1:b_close]
        nums = list(_NUMBER_RE.finditer(inner))
        if len(nums) < 4:
            search_idx = match_end
            continue

        coord_vectors: List[torch.Tensor] = []
        coord_counts: List[int] = []
        coord_debug: List[Dict[str, Any]] = []
        stacked_token_indices: List[int] = []
        valid = True
        for j in range(4):
            nm = nums[j]
            s_abs = (b_open + 1) + nm.start()
            e_abs = (b_open + 1) + nm.end()
            coord_token_indices: List[int] = []
            for ti, (ts, te) in enumerate(token_spans):
                if te <= s_abs or ts >= e_abs:
                    continue
                overlap_s = max(ts, s_abs)
                overlap_e = min(te, e_abs)
                overlap = text[overlap_s:overlap_e]
                if any(c in number_chars for c in overlap):
                    coord_token_indices.append(ti)

            coord_token_indices = sorted(set(coord_token_indices))
            if not coord_token_indices:
                valid = False
                break

            coord_hidden = hidden_states[coord_token_indices]
            coord_vectors.append(coord_hidden.float().mean(dim=0))
            coord_counts.append(len(coord_token_indices))
            stacked_token_indices.extend(coord_token_indices)
            coord_debug.append(
                {
                    "coord_index": j,
                    "number_text": nm.group(0),
                    "token_indices": coord_token_indices,
                    "token_texts": [token_strs[ti] for ti in coord_token_indices],
                }
            )

        search_idx = match_end
        if not valid:
            continue

        pred_bbox_orig_xyxy = convert_input_bbox_to_original_xyxy(
            list(bbox_2d[:4]),
            original_width=instance["orig_width"],
            original_height=instance["orig_height"],
            input_width=instance["input_width"],
            input_height=instance["input_height"],
        )
        if pred_bbox_orig_xyxy is None:
            continue

        pred_category_id = map_label_to_category_id(box.get("label", ""), categories_dict)
        stacked_token_indices = sorted(stacked_token_indices)
        stacked_token_hidden = hidden_states[stacked_token_indices].float() if stacked_token_indices else None
        stacked_token_texts = [token_strs[ti] for ti in stacked_token_indices]
        stacked_token_count = len(stacked_token_indices)
        stacked_token_truncated = False
        token_stack_features = None
        token_stack_mask = None
        if feature_mode == "token_stack":
            if stack_max_tokens <= 0:
                raise ValueError(f"stack_max_tokens must be positive for token_stack mode, got {stack_max_tokens}")
            hidden_size = int(hidden_states.shape[-1])
            token_stack_features = torch.zeros((stack_max_tokens, hidden_size), dtype=torch.float32)
            token_stack_mask = torch.zeros((stack_max_tokens,), dtype=torch.bool)
            if stacked_token_hidden is not None and stacked_token_count > 0:
                used = min(stack_max_tokens, stacked_token_count)
                token_stack_features[:used] = stacked_token_hidden[:used]
                token_stack_mask[:used] = True
                stacked_token_truncated = stacked_token_count > stack_max_tokens

        record = {
            "prompt_id": int(instance["prompt_id"]),
            "image_id": int(instance["image_id"]),
            "box_index": int(box_idx),
            "coord_token_count": coord_counts,
            "stacked_token_count": int(stacked_token_count),
            "stacked_token_truncated": bool(stacked_token_truncated),
            "pred_bbox_input_xyxy": [float(_safe_float(v)) for v in bbox_2d[:4]],
            "pred_bbox_orig_xyxy": pred_bbox_orig_xyxy,
            "pred_label_text": str(box.get("label", "")),
            "pred_category_id": pred_category_id,
            "matched_gt_index": -1,
            "target_iou": 0.0,
        }
        if feature_mode == "coord_mean":
            record["coord_features"] = torch.stack(coord_vectors, dim=0)
        elif feature_mode == "token_stack":
            record["token_stack_features"] = token_stack_features
            record["token_stack_mask"] = token_stack_mask
        else:
            raise ValueError(f"Unsupported feature_mode={feature_mode}")
        records.append(record)
        if debug_alignment and debug_alignment_state is not None and debug_alignment_state["remaining"] > 0:
            logger.info(
                "[ALIGNMENT] dataset=%s prompt_id=%s box_index=%s label=%s bbox_2d=%s",
                instance.get("dataset_name", "unknown"),
                instance["prompt_id"],
                box_idx,
                box.get("label", ""),
                bbox_2d[:4],
            )
            logger.info("[ALIGNMENT] matched_bbox_substring=%s", text[b_open:b_close + 1])
            for item in coord_debug:
                logger.info(
                    "[ALIGNMENT] coord=%s number=%s token_indices=%s token_texts=%s",
                    item["coord_index"],
                    item["number_text"],
                    item["token_indices"],
                    item["token_texts"],
                )
            logger.info(
                "[ALIGNMENT] feature_mode=%s stacked_token_count=%s stacked_token_texts=%s truncated=%s",
                feature_mode,
                stacked_token_count,
                stacked_token_texts,
                stacked_token_truncated,
            )
            logger.info("[ALIGNMENT] output_text=%s", output_text)
            debug_alignment_state["remaining"] -= 1

    return records


def compute_iou_xyxy(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return float(inter_area / union)


def attach_iou_targets(records: List[Dict[str, Any]], gt_boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    indexed_gt = list(gt_boxes)
    candidate_pairs: List[Tuple[float, int, int]] = []

    for pred_idx, record in enumerate(records):
        pred_category_id = record.get("pred_category_id", None)
        if pred_category_id is None:
            continue
        for gt_idx, gt in enumerate(indexed_gt):
            if int(gt["category_id"]) != int(pred_category_id):
                continue
            iou = compute_iou_xyxy(record["pred_bbox_orig_xyxy"], gt["bbox_orig_xyxy"])
            if iou > 0.0:
                candidate_pairs.append((iou, pred_idx, gt_idx))

    candidate_pairs.sort(key=lambda x: x[0], reverse=True)
    used_preds = set()
    used_gts = set()
    for iou, pred_idx, gt_idx in candidate_pairs:
        if pred_idx in used_preds or gt_idx in used_gts:
            continue
        used_preds.add(pred_idx)
        used_gts.add(gt_idx)
        records[pred_idx]["target_iou"] = float(iou)
        records[pred_idx]["matched_gt_index"] = int(indexed_gt[gt_idx]["gt_index"])

    return records


class ShardWriter:
    def __init__(self, output_dir: str, max_examples_per_shard: int, feature_mode: str, stack_max_tokens: int):
        self.output_dir = output_dir
        self.max_examples_per_shard = max_examples_per_shard
        self.feature_mode = feature_mode
        self.stack_max_tokens = stack_max_tokens
        self.records: List[Dict[str, Any]] = []
        self.shard_count = 0
        self.total_examples = 0
        self.total_truncated_examples = 0
        os.makedirs(self.output_dir, exist_ok=True)

    def add(self, record: Dict[str, Any]) -> None:
        self.records.append(record)
        if len(self.records) >= self.max_examples_per_shard:
            self.flush()

    def flush(self) -> None:
        if not self.records:
            return

        shard_path = os.path.join(self.output_dir, f"shard_{self.shard_count:05d}.pt")
        shard = {
            "target_iou": torch.tensor([rec["target_iou"] for rec in self.records], dtype=torch.float32),
            "pred_bbox_orig_xyxy": torch.tensor([rec["pred_bbox_orig_xyxy"] for rec in self.records], dtype=torch.float32),
            "pred_bbox_input_xyxy": torch.tensor([rec["pred_bbox_input_xyxy"] for rec in self.records], dtype=torch.float32),
            "image_id": torch.tensor([rec["image_id"] for rec in self.records], dtype=torch.long),
            "prompt_id": torch.tensor([rec["prompt_id"] for rec in self.records], dtype=torch.long),
            "box_index": torch.tensor([rec["box_index"] for rec in self.records], dtype=torch.long),
            "matched_gt_index": torch.tensor([rec["matched_gt_index"] for rec in self.records], dtype=torch.long),
            "coord_token_count": torch.tensor([rec["coord_token_count"] for rec in self.records], dtype=torch.int32),
            "stacked_token_count": torch.tensor([rec["stacked_token_count"] for rec in self.records], dtype=torch.int32),
            "stacked_token_truncated": torch.tensor([rec["stacked_token_truncated"] for rec in self.records], dtype=torch.bool),
            "pred_label_text": [rec["pred_label_text"] for rec in self.records],
            "dataset_name": [rec["dataset_name"] for rec in self.records],
            "feature_mode": self.feature_mode,
        }
        if self.feature_mode == "coord_mean":
            shard["coord_features"] = torch.stack([rec["coord_features"] for rec in self.records], dim=0).to(torch.float16)
        elif self.feature_mode == "token_stack":
            shard["token_stack_features"] = torch.stack([rec["token_stack_features"] for rec in self.records], dim=0).to(torch.float16)
            shard["token_stack_mask"] = torch.stack([rec["token_stack_mask"] for rec in self.records], dim=0)
            shard["stack_max_tokens"] = int(self.stack_max_tokens)
        else:
            raise ValueError(f"Unsupported feature_mode={self.feature_mode}")
        torch.save(shard, shard_path)
        self.total_examples += len(self.records)
        self.total_truncated_examples += sum(1 for rec in self.records if rec["stacked_token_truncated"])
        self.shard_count += 1
        self.records = []


def write_manifest(
    *,
    output_dir: str,
    base_model_path: str,
    lora_model_path_root: Optional[str],
    lora_checkpoint: Optional[str],
    eval_mode: str,
    dataset_names: List[str],
    sharegpt_paths: Dict[str, str],
    lora_paths: Dict[str, Optional[str]],
    hidden_size: int,
    feature_mode: str,
    stack_max_tokens: int,
    shard_count: int,
    total_examples: int,
    total_truncated_examples: int,
) -> None:
    manifest = {
        "base_model_path": base_model_path,
        "lora_model_path_root": lora_model_path_root,
        "lora_checkpoint": lora_checkpoint,
        "split": "train",
        "eval_mode": eval_mode,
        "feature_mode": feature_mode,
        "pooling": "per_coordinate_mean" if feature_mode == "coord_mean" else None,
        "stack_max_tokens": int(stack_max_tokens) if feature_mode == "token_stack" else None,
        "label_definition": "same_class_one_to_one_greedy_iou",
        "prompt_source_description": "ShareGPT train prompts matched to COCO train images",
        "hidden_size": int(hidden_size),
        "dataset_names": dataset_names,
        "sharegpt_paths": sharegpt_paths,
        "lora_paths": lora_paths,
        "shard_count": int(shard_count),
        "total_examples": int(total_examples),
        "total_truncated_examples": int(total_truncated_examples),
    }
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)


def process_dataset(
    *,
    dataset_dir: str,
    dataset_name: str,
    sharegpt_root: str,
    eval_mode: str,
    model,
    processor,
    model_name: str,
    writer: ShardWriter,
    hidden_size_holder: Dict[str, Optional[int]],
    feature_mode: str = "coord_mean",
    stack_max_tokens: int = 14,
    debug_alignment: bool = False,
    debug_alignment_state: Optional[Dict[str, int]] = None,
) -> str:
    split = "train"
    split_folder = os.path.join(dataset_dir, split)
    annotations, _ = load_split_annotations(dataset_dir, split)
    all_images = annotations.get("images", [])
    categories = annotations.get("categories", [])
    categories_dict = {int(cat["id"]): str(cat["name"]) for cat in categories}
    gt_by_image = build_gt_by_image(annotations)

    samples, sharegpt_path = load_sharegpt_samples(sharegpt_root, dataset_name, split, eval_mode)
    image_lookup = build_image_lookup_from_coco(split_folder, all_images)
    grouped = group_sharegpt_samples_by_image(samples, image_lookup, split)
    instances = build_prompt_instances_for_dataset(grouped, split_folder, model_name)

    logger.info(f"[DATASET] dataset={dataset_name} sharegpt={sharegpt_path} prompts={len(instances)}")
    for instance in tqdm(instances, desc=f"Generating {dataset_name}", unit="prompt"):
        try:
            instance["dataset_name"] = dataset_name
            bundle = generate_with_hidden_states(messages=instance["messages"], model=model, processor=processor)
            parsed_boxes = parse_qwen_response(bundle["output_text"], logger)
            records = extract_box_feature_records(
                output_text=bundle["output_text"],
                parsed_boxes=parsed_boxes,
                token_strs=bundle["generated_token_strs"],
                hidden_states=bundle["generated_last_hidden_states"],
                instance=instance,
                categories_dict=categories_dict,
                feature_mode=feature_mode,
                stack_max_tokens=stack_max_tokens,
                debug_alignment=debug_alignment,
                debug_alignment_state=debug_alignment_state,
            )
            labeled_records = attach_iou_targets(records, gt_by_image.get(int(instance["image_id"]), []))
            for record in labeled_records:
                record["dataset_name"] = dataset_name
                writer.add(record)
                if hidden_size_holder["hidden_size"] is None:
                    if feature_mode == "coord_mean":
                        hidden_size_holder["hidden_size"] = int(record["coord_features"].shape[-1])
                    else:
                        hidden_size_holder["hidden_size"] = int(record["token_stack_features"].shape[-1])
        except Exception as e:
            logger.exception(
                f"Failed to build feature examples for dataset={dataset_name} prompt_id={instance['prompt_id']}: {e}"
            )

    return sharegpt_path


def sanitize_path_component(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._") or "default"


def discover_dataset_dirs(data_dir: str) -> List[str]:
    all_dirs = []
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "train")):
            all_dirs.append(path)
    return all_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate train-split per-box feature dataset for Qwen ShareGPT OD confidence head.")
    parser.add_argument("--sharegpt_root", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--base_model_path", type=str, required=True)
    parser.add_argument("--lora_model_path_root", type=str, default=None)
    parser.add_argument("--lora_checkpoint", type=str, default=None)
    parser.add_argument("--eval_mode", type=str, required=True, choices=list(EVAL_MODE_TO_FILENAME.keys()))
    parser.add_argument("--save_dir", type=str, default="./box_feature_datasets")
    parser.add_argument("--batch_size", type=int, default=1, help="Reserved for future batching; v1 processes prompts sequentially.")
    parser.add_argument("--max_examples_per_shard", type=int, default=512)
    parser.add_argument("--feature_mode", type=str, default="coord_mean", choices=["coord_mean", "token_stack"])
    parser.add_argument("--stack_max_tokens", type=int, default=14, help="Pad/truncate token_stack features to this many tokens per box.")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional dataset names to process.")
    parser.add_argument("--parallel", action="store_true", help="Process datasets in parallel, one worker per visible GPU.")
    parser.add_argument("--debug_alignment", action="store_true", help="Print decoded token text used for pooled coordinate features.")
    parser.add_argument("--debug_alignment_limit", type=int, default=20, help="Maximum number of saved box entries to print for alignment debugging.")
    args = parser.parse_args()

    if args.parallel and not _is_worker_process():
        visible_gpu_ids = _visible_gpu_ids_from_env_or_torch()
        child_args = _args_without_auto_parallel(sys.argv[1:])
        _spawn_auto_parallel_workers(os.path.abspath(__file__), child_args, visible_gpu_ids)
        return

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    set_seed(args.seed)

    logger.info(f"ShareGPT root: {args.sharegpt_root}")
    logger.info(f"Data dir: {args.data_dir}")
    logger.info(f"Base model path: {args.base_model_path}")
    logger.info(f"LoRA root: {args.lora_model_path_root}")
    logger.info(f"LoRA checkpoint: {args.lora_checkpoint}")
    logger.info(f"Eval mode: {args.eval_mode}")
    logger.info(f"Feature mode: {args.feature_mode}")
    if args.feature_mode == "token_stack":
        logger.info(f"Stack max tokens: {args.stack_max_tokens}")
    if args.batch_size != 1:
        logger.info("batch_size is accepted for interface compatibility; local HF Stage 1 currently processes one prompt at a time.")
    worker_rank, worker_world = _get_worker_rank_and_world()
    if _is_worker_process():
        logger.info(f"[parallel] worker rank={worker_rank}/{worker_world} on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    model_name = (
        os.path.basename(os.path.normpath(args.lora_model_path_root))
        if args.lora_model_path_root
        else os.path.basename(os.path.normpath(args.base_model_path))
    )
    run_output_dir = os.path.join(args.save_dir, model_name, f"{args.eval_mode}_train")
    os.makedirs(run_output_dir, exist_ok=True)

    dataset_dirs = discover_dataset_dirs(args.data_dir)
    if args.datasets:
        allow = set(args.datasets)
        dataset_dirs = [d for d in dataset_dirs if os.path.basename(d) in allow]
    if _is_worker_process():
        dataset_dirs = [d for idx, d in enumerate(dataset_dirs) if idx % worker_world == worker_rank]

    if not dataset_dirs:
        raise FileNotFoundError(f"No dataset directories with a train split were found under {args.data_dir}")
    logger.info("Selected datasets: %s", [os.path.basename(d) for d in dataset_dirs])

    dataset_summaries: List[Dict[str, Any]] = []
    shared_model = None
    shared_processor = None
    debug_alignment_state = {"remaining": max(0, int(args.debug_alignment_limit))}
    if not args.lora_model_path_root:
        shared_model, shared_processor = load_qwen_hf_model(args.base_model_path, lora_path=None)

    t0 = time.perf_counter()
    for dataset_dir in dataset_dirs:
        dataset_name = os.path.basename(dataset_dir)
        lora_path = None
        if args.lora_model_path_root:
            lora_path = resolve_lora_path(
                lora_model_path_root=args.lora_model_path_root,
                dataset_name=dataset_name,
                eval_mode=args.eval_mode,
                lora_checkpoint=args.lora_checkpoint,
            )
        if args.lora_model_path_root:
            logger.info(f"Loading model for dataset={dataset_name} lora_path={lora_path}")
            model, processor = load_qwen_hf_model(args.base_model_path, lora_path=lora_path)
        else:
            model, processor = shared_model, shared_processor

        dataset_output_dir = os.path.join(run_output_dir, sanitize_path_component(dataset_name))
        writer = ShardWriter(
            output_dir=dataset_output_dir,
            max_examples_per_shard=args.max_examples_per_shard,
            feature_mode=args.feature_mode,
            stack_max_tokens=args.stack_max_tokens,
        )
        hidden_size_holder = {"hidden_size": None}

        sharegpt_path = process_dataset(
            dataset_dir=dataset_dir,
            dataset_name=dataset_name,
            sharegpt_root=args.sharegpt_root,
            eval_mode=args.eval_mode,
            model=model,
            processor=processor,
            model_name=model_name,
            writer=writer,
            hidden_size_holder=hidden_size_holder,
            feature_mode=args.feature_mode,
            stack_max_tokens=args.stack_max_tokens,
            debug_alignment=args.debug_alignment,
            debug_alignment_state=debug_alignment_state,
        )
        writer.flush()
        write_manifest(
            output_dir=dataset_output_dir,
            base_model_path=args.base_model_path,
            lora_model_path_root=args.lora_model_path_root,
            lora_checkpoint=args.lora_checkpoint,
            eval_mode=args.eval_mode,
            dataset_names=[dataset_name],
            sharegpt_paths={dataset_name: sharegpt_path},
            lora_paths={dataset_name: lora_path},
            hidden_size=hidden_size_holder["hidden_size"] or 0,
            feature_mode=args.feature_mode,
            stack_max_tokens=args.stack_max_tokens,
            shard_count=writer.shard_count,
            total_examples=writer.total_examples,
            total_truncated_examples=writer.total_truncated_examples,
        )
        dataset_summaries.append(
            {
                "dataset_name": dataset_name,
                "output_dir": dataset_output_dir,
                "sharegpt_path": sharegpt_path,
                "lora_path": lora_path,
                "feature_mode": args.feature_mode,
                "stack_max_tokens": args.stack_max_tokens if args.feature_mode == "token_stack" else None,
                "shard_count": writer.shard_count,
                "total_examples": writer.total_examples,
                "total_truncated_examples": writer.total_truncated_examples,
                "hidden_size": hidden_size_holder["hidden_size"] or 0,
            }
        )
        logger.info(
            f"[DATASET_DONE] dataset={dataset_name} output_dir={dataset_output_dir} "
            f"shards={writer.shard_count} examples={writer.total_examples}"
        )
        if args.lora_model_path_root:
            del model
            del processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary_path = os.path.join(run_output_dir, "run_summary.json")
    with open(summary_path, "w") as f:
        json.dump(
            {
                "base_model_path": args.base_model_path,
                "lora_model_path_root": args.lora_model_path_root,
                "lora_checkpoint": args.lora_checkpoint,
                "eval_mode": args.eval_mode,
                "split": "train",
                "feature_mode": args.feature_mode,
                "stack_max_tokens": args.stack_max_tokens if args.feature_mode == "token_stack" else None,
                "datasets": dataset_summaries,
            },
            f,
            indent=2,
        )

    logger.info(
        f"Completed Stage 1 dataset generation in {time.perf_counter() - t0:.2f}s. "
        f"output_dir={run_output_dir} datasets={len(dataset_summaries)}"
    )


if __name__ == "__main__":
    main()
