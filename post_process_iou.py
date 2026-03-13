import os
import json
import glob
from typing import Dict, List, Tuple, Any, Optional


PRED_ROOT = "/scratch/siyili/results-rerun/qwen3vl-8b-newpromt/results/qwen3vl-8b-newpromt_by_class_with_description_vllm_bbox_coord_avg_checkpoint-800"
GT_ROOT = "/home/siyili/rf-20-vl-benchmark/data/rf20vl"
OUT_ROOT = PRED_ROOT + "_iou"

def xywh_to_xyxy(b: List[float]) -> Tuple[float, float, float, float]:
    x, y, w, h = map(float, b)
    return x, y, x + max(0.0, w), y + max(0.0, h)


def area_xyxy(box: Tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    a_area = area_xyxy(a)
    b_area = area_xyxy(b)
    union = a_area + b_area - inter

    return float(inter / union) if union > 0 else 0.0


def giou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """
    GIoU in [-1, 1].
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    # intersection
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    a_area = area_xyxy(a)
    b_area = area_xyxy(b)
    union = a_area + b_area - inter
    iou = float(inter / union) if union > 0 else 0.0

    # smallest enclosing box
    cx1 = min(ax1, bx1)
    cy1 = min(ay1, by1)
    cx2 = max(ax2, bx2)
    cy2 = max(ay2, by2)
    c_area = area_xyxy((cx1, cy1, cx2, cy2))

    if c_area <= 0:
        return iou

    giou = iou - (c_area - union) / c_area

    # numerical safety
    if giou < -1.0:
        giou = -1.0
    elif giou > 1.0:
        giou = 1.0

    return float(giou)


def giou_to_confidence(v: float) -> float:
    """
    Map GIoU from [-1, 1] to confidence in [0, 1].
    """
    v = float(v)
    if v < -1.0:
        v = -1.0
    elif v > 1.0:
        v = 1.0
    return (v + 1.0) / 2.0


def load_gt_map(gt_json_path: str) -> Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]:
    """
    Returns dict keyed by (image_id, category_id) -> list of GT boxes in xyxy.
    """
    with open(gt_json_path, "r") as f:
        gt = json.load(f)

    m: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]] = {}
    for ann in gt.get("annotations", []):
        img_id = ann.get("image_id", None)
        cat_id = ann.get("category_id", None)
        bbox = ann.get("bbox", None)
        if img_id is None or cat_id is None or not bbox or len(bbox) != 4:
            continue
        xyxy = xywh_to_xyxy(bbox)
        m.setdefault((int(img_id), int(cat_id)), []).append(xyxy)
    return m


def apply_oracle_giou_scores(
    preds: List[Dict[str, Any]],
    gt_map: Dict[Tuple[int, int], List[Tuple[float, float, float, float]]]
) -> List[Dict[str, Any]]:
    """
    For each prediction, set score = max_{GT same image/category} ((GIoU + 1) / 2).
    """
    out = []
    for p in preds:
        if not isinstance(p, dict):
            continue

        img_id = p.get("image_id", None)
        cat_id = p.get("category_id", None)
        bbox = p.get("bbox", None)  # xywh

        if img_id is None or cat_id is None or not bbox or len(bbox) != 4:
            p2 = dict(p)
            p2["score"] = 0.0
            out.append(p2)
            continue

        pred_xyxy = xywh_to_xyxy(bbox)
        gts = gt_map.get((int(img_id), int(cat_id)), [])

        if not gts:
            best_giou = -1.0
        else:
            best_giou = -1.0
            for gt_xyxy in gts:
                best_giou = max(best_giou, giou_xyxy(pred_xyxy, gt_xyxy))

        p2 = dict(p)
        p2["score"] = float(giou_to_confidence(best_giou))
        out.append(p2)

    return out


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)

    pred_files = sorted(glob.glob(os.path.join(PRED_ROOT, "predictions_*.json")))
    if not pred_files:
        raise FileNotFoundError(f"No predictions_*.json found in {PRED_ROOT}")

    for pred_path in pred_files:
        base = os.path.basename(pred_path)
        # predictions_<datasetname>.json
        dataset = base[len("predictions_") : -len(".json")]
        gt_path = os.path.join(GT_ROOT, dataset, "test", "_annotations.coco.json")

        if not os.path.exists(gt_path):
            print(f"[skip] GT not found for dataset={dataset}: {gt_path}")
            continue

        print(f"[proc] {dataset}")
        with open(pred_path, "r") as f:
            preds = json.load(f)
        if not isinstance(preds, list):
            print(f"[warn] predictions file not a list: {pred_path}")
            continue

        gt_map = load_gt_map(gt_path)
        preds_giou = apply_oracle_giou_scores(preds, gt_map)

        out_path = os.path.join(OUT_ROOT, base)
        with open(out_path, "w") as f:
            json.dump(preds_giou, f, indent=2)

        print(f"  wrote: {out_path}  (n_preds={len(preds_giou)})")

    print("[done]")


if __name__ == "__main__":
    main()