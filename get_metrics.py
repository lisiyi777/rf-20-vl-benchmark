import os
import json
import glob
import argparse
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from collections import defaultdict
from rf100vl.util import get_basename, get_category
import numpy as np

from collections import defaultdict

def _xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]

def _iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return 0.0 if union <= 0 else inter / union

def _nms_xywh(dets, iou_thresh=0.5):
    """dets: list of COCO det dicts with bbox=[x,y,w,h], score"""
    if not dets:
        return dets
    dets = sorted(dets, key=lambda d: float(d.get("score", 0.0)), reverse=True)
    keep = []
    for d in dets:
        b = _xywh_to_xyxy(d["bbox"])
        ok = True
        for kd in keep:
            kb = _xywh_to_xyxy(kd["bbox"])
            if _iou_xyxy(b, kb) >= iou_thresh:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep

def apply_nms_coco(detections_all, iou_thresh=0.5):
    """Apply NMS per (image_id, category_id) group."""
    grouped = defaultdict(list)
    for d in detections_all:
        if not isinstance(d, dict):
            continue
        if "image_id" not in d or "category_id" not in d or "bbox" not in d:
            continue
        grouped[(d["image_id"], d["category_id"])].append(d)

    out = []
    new_id = 0
    for (img_id, cat_id), dets in grouped.items():
        kept = _nms_xywh(dets, iou_thresh=iou_thresh)
        for d in kept:
            dd = dict(d)
            dd["id"] = new_id
            new_id += 1
            out.append(dd)
    return out

def parse_args():
    parser = argparse.ArgumentParser(description="COCO evaluation for RF-20-VL")
    parser.add_argument(
        "--result_dir",
        type=str,
        default="/scratch/siyili/results/baseline/results/qwen3vl-8b_single_instruction_instruction_vllm_parallel/",
        help="Directory containing prediction results"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/home/siyili/rf-20-vl-benchmark/data/rf20vl",
        help="Root directory of RF-20-VL datasets"
    )
    parser.add_argument("--nms", action="store_true", help="Apply per-class per-image NMS before COCOeval")
    parser.add_argument("--nms_iou", type=float, default=0.5, help="NMS IoU threshold")

    return parser.parse_args()


def main():
    args = parse_args()

    RESULT_DIR = args.result_dir
    DATA_DIR = args.data_dir

    all_dataset_dirs = {
        os.path.basename(d): d
        for d in glob.glob(os.path.join(DATA_DIR, "*"))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "test"))
    }

    finals = defaultdict(list)
    df = {}
    tot = 0

    for d in os.listdir(RESULT_DIR):
        if d.startswith("evaluation") or d.endswith(".pkl"):
            continue

        dataset_name = (d.split("_")[1]).split(".")[0]
        dataset_dir = all_dataset_dirs[dataset_name]
        test_dir = os.path.join(dataset_dir, "test")
        ann_path = os.path.join(test_dir, "_annotations.coco.json")

        coco_gt = COCO(ann_path)

        predictions_path = os.path.join(
            RESULT_DIR, f"predictions_{dataset_name}.json"
        )

        with open(predictions_path, "r", encoding="utf-8") as f:
            detections_all = json.load(f)

        if args.nms:
            before = len(detections_all)
            detections_all = apply_nms_coco(detections_all, iou_thresh=args.nms_iou)
            after = len(detections_all)
            print(f"[{dataset_name}] NMS: {before} -> {after} detections (iou={args.nms_iou})")

        if not detections_all:
            print(f"[WARN] Empty predictions for {dataset_name}: {predictions_path}")
            stats_dict = {
                "AP_50_95": 0.0, "AP_50": 0.0, "AP_75": 0.0,
                "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0,
                "AR_1": 0.0, "AR_10": 0.0, "AR_100": 0.0,
                "AR_small": 0.0, "AR_medium": 0.0, "AR_large": 0.0,
            }
            eval_results_path = os.path.join(
                RESULT_DIR, f"evaluation_{dataset_name}.json"
            )
            with open(eval_results_path, "w", encoding="utf-8") as f:
                json.dump(stats_dict, f, indent=2)

            df[dataset_name] = 0.0
            continue

        coco_dt = coco_gt.loadRes(detections_all)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats
        stats_dict = {
            "AP_50_95": stats[0],
            "AP_50": stats[1],
            "AP_75": stats[2],
            "AP_small": stats[3],
            "AP_medium": stats[4],
            "AP_large": stats[5],
            "AR_1": stats[6],
            "AR_10": stats[7],
            "AR_100": stats[8],
            "AR_small": stats[9],
            "AR_medium": stats[10],
            "AR_large": stats[11],
        }

        eval_results_path = os.path.join(
            RESULT_DIR, f"evaluation_{dataset_name}.json"
        )
        with open(eval_results_path, "w", encoding="utf-8") as f:
            json.dump(stats_dict, f, indent=2)

        print(f"Saved evaluation results to {eval_results_path}")

        score = stats_dict["AP_50_95"] * 100
        cat = get_category(dataset_name)
        finals[cat].append(score)
        df[dataset_name] = score
        tot += score

    with open(os.path.join(RESULT_DIR, "evaluation_all_datasets.json"), "w") as f:
        json.dump(df, f, indent=4, sort_keys=True)

    output = []
    for k, v in finals.items():
        avg = np.mean(v)
        print(f"{k}: {avg}")
        output.append({k: avg})

    output.append({"all": tot / 20})

    with open(os.path.join(RESULT_DIR, "evaluation_per_category.json"), "w") as f:
        json.dump(output, f, indent=4)


if __name__ == "__main__":
    main()


