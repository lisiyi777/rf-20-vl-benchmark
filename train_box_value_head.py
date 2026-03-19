import os
import json
import math
import random
import logging
import argparse
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# TODO:
# 1. convert stack dataset to avg pool dataset
# 2. remove the summary files, only predictions_xxx.json should be saved
# 3. CE loss
# 4. is manifest necessary? max samples
# 5. Skip existing datasets
# 6. Hidden states of full sequence or generating time?


logger = logging.getLogger(__name__)


def set_seed(seed: int = 100) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rankdata(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    ranks = [0.0] * len(values)
    for pos, idx in enumerate(order, start=1):
        ranks[idx] = float(pos)
    sorted_values = [values[i] for i in order]
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_values[j] == sorted_values[i]:
            j += 1
        if j - i > 1:
            avg_rank = (i + 1 + j) / 2.0
            for idx in order[i:j]:
                ranks[idx] = avg_rank
        i = j
    return ranks


def _finite_pairs(x: List[float], y: List[float]) -> Tuple[List[float], List[float]]:
    xs = []
    ys = []
    for a, b in zip(x, y):
        if math.isfinite(float(a)) and math.isfinite(float(b)):
            xs.append(float(a))
            ys.append(float(b))
    return xs, ys


def spearman(x: List[float], y: List[float]) -> float:
    x, y = _finite_pairs(x, y)
    if len(x) < 3:
        return float("nan")
    rx = rankdata(x)
    ry = rankdata(y)
    rx_mean = sum(rx) / len(rx)
    ry_mean = sum(ry) / len(ry)
    rx_centered = [v - rx_mean for v in rx]
    ry_centered = [v - ry_mean for v in ry]
    denom = math.sqrt(sum(v * v for v in rx_centered)) * math.sqrt(sum(v * v for v in ry_centered))
    if denom == 0:
        return float("nan")
    numer = sum(a * b for a, b in zip(rx_centered, ry_centered))
    return float(numer / denom)


def pearson(x: List[float], y: List[float]) -> float:
    x, y = _finite_pairs(x, y)
    if len(x) < 2:
        return float("nan")
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)
    x_centered = [v - x_mean for v in x]
    y_centered = [v - y_mean for v in y]
    denom = math.sqrt(sum(v * v for v in x_centered)) * math.sqrt(sum(v * v for v in y_centered))
    if denom == 0:
        return float("nan")
    numer = sum(a * b for a, b in zip(x_centered, y_centered))
    return float(numer / denom)


def sanitize_path_component(name: str) -> str:
    out = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(name))
    return out.strip("._") or "default"


class DatasetBundle:
    def __init__(
        self,
        dataset_name: str,
        feature_mode: str,
        input_dim: int,
        features: torch.Tensor,
        targets: torch.Tensor,
        image_ids: torch.Tensor,
        prompt_ids: torch.Tensor,
        box_indices: torch.Tensor,
        matched_gt_indices: torch.Tensor,
        source_dir: str,
        manifest: Dict,
        token_mask: Optional[torch.Tensor] = None,
        hidden_size: Optional[int] = None,
        stack_max_tokens: Optional[int] = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.feature_mode = feature_mode
        self.input_dim = input_dim
        self.features = features
        self.targets = targets
        self.image_ids = image_ids
        self.prompt_ids = prompt_ids
        self.box_indices = box_indices
        self.matched_gt_indices = matched_gt_indices
        self.source_dir = source_dir
        self.manifest = manifest
        self.token_mask = token_mask
        self.hidden_size = hidden_size
        self.stack_max_tokens = stack_max_tokens


class ValueHeadMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def discover_dataset_dirs(feature_root: str, dataset_filter: Optional[List[str]] = None) -> List[str]:
    if not os.path.isdir(feature_root):
        raise FileNotFoundError(f"Feature root does not exist: {feature_root}")

    dirs = []
    allow = set(dataset_filter) if dataset_filter else None
    for name in sorted(os.listdir(feature_root)):
        path = os.path.join(feature_root, name)
        if not os.path.isdir(path):
            continue
        if not os.path.exists(os.path.join(path, "manifest.json")):
            continue
        if not any(f.startswith("shard_") and f.endswith(".pt") for f in os.listdir(path)):
            continue
        if allow is not None and name not in allow:
            continue
        dirs.append(path)
    return dirs


def load_dataset_bundle(dataset_dir: str, feature_mode: str) -> DatasetBundle:
    manifest_path = os.path.join(dataset_dir, "manifest.json")
    with open(manifest_path, "r") as f:
        manifest = json.load(f)

    shard_paths = sorted(
        os.path.join(dataset_dir, f)
        for f in os.listdir(dataset_dir)
        if f.startswith("shard_") and f.endswith(".pt")
    )
    if not shard_paths:
        raise FileNotFoundError(f"No shard_*.pt files found in {dataset_dir}")

    probe_shard = torch.load(shard_paths[0], map_location="cpu")
    manifest_mode = manifest.get("feature_mode", None)
    inferred_mode = manifest_mode
    if inferred_mode is None:
        inferred_mode = probe_shard.get("feature_mode", None)
    if inferred_mode is None:
        if "coord_features" in probe_shard:
            inferred_mode = "coord_mean"
        elif "token_stack_features" in probe_shard:
            inferred_mode = "token_stack"
    if inferred_mode != feature_mode:
        raise ValueError(
            f"Dataset {dataset_dir} has feature_mode={inferred_mode}, expected {feature_mode}"
        )

    features_all = []
    targets_all = []
    image_ids_all = []
    prompt_ids_all = []
    box_indices_all = []
    matched_gt_indices_all = []
    token_masks_all = []
    hidden_size = None
    stack_max_tokens = None

    for shard_path in shard_paths:
        shard = torch.load(shard_path, map_location="cpu")
        shard_mode = shard.get("feature_mode", None)
        if shard_mode is None:
            if "coord_features" in shard:
                shard_mode = "coord_mean"
            elif "token_stack_features" in shard:
                shard_mode = "token_stack"
        if shard_mode != feature_mode:
            raise ValueError(f"Shard {shard_path} has feature_mode={shard_mode}, expected {feature_mode}")
        if feature_mode == "coord_mean":
            if "coord_features" not in shard:
                raise KeyError(f"Shard {shard_path} missing coord_features")
            coord_features = shard["coord_features"].float()
            if coord_features.ndim != 3 or coord_features.shape[1] != 4:
                raise ValueError(f"Expected coord_features [N, 4, H], got {tuple(coord_features.shape)} in {shard_path}")
            n, _, h = coord_features.shape
            hidden_size = h
            features_all.append(coord_features.reshape(n, 4 * h))
        elif feature_mode == "token_stack":
            if "token_stack_features" not in shard or "token_stack_mask" not in shard:
                raise KeyError(f"Shard {shard_path} missing token_stack_features/token_stack_mask")
            token_stack_features = shard["token_stack_features"].float()
            token_stack_mask = shard["token_stack_mask"].bool()
            if token_stack_features.ndim != 3:
                raise ValueError(f"Expected token_stack_features [N, T, H], got {tuple(token_stack_features.shape)} in {shard_path}")
            if token_stack_mask.ndim != 2:
                raise ValueError(f"Expected token_stack_mask [N, T], got {tuple(token_stack_mask.shape)} in {shard_path}")
            if token_stack_features.shape[:2] != token_stack_mask.shape:
                raise ValueError(
                    f"token_stack_features/token_stack_mask shape mismatch in {shard_path}: "
                    f"{tuple(token_stack_features.shape)} vs {tuple(token_stack_mask.shape)}"
                )
            n, t, h = token_stack_features.shape
            hidden_size = h
            stack_max_tokens = int(shard.get("stack_max_tokens", t))
            features_all.append(token_stack_features.reshape(n, t * h))
            token_masks_all.append(token_stack_mask)
        else:
            raise ValueError(f"Unsupported feature_mode={feature_mode}")
        targets_all.append(shard["target_iou"].float())
        image_ids_all.append(shard["image_id"].long())
        prompt_ids_all.append(shard["prompt_id"].long())
        box_indices_all.append(shard["box_index"].long())
        matched_gt_indices_all.append(shard["matched_gt_index"].long())

    features = torch.cat(features_all, dim=0)
    targets = torch.cat(targets_all, dim=0)
    image_ids = torch.cat(image_ids_all, dim=0)
    prompt_ids = torch.cat(prompt_ids_all, dim=0)
    box_indices = torch.cat(box_indices_all, dim=0)
    matched_gt_indices = torch.cat(matched_gt_indices_all, dim=0)
    token_mask = torch.cat(token_masks_all, dim=0) if token_masks_all else None

    dataset_name = manifest.get("dataset_names", [os.path.basename(dataset_dir)])[0]
    input_dim = int(features.shape[1])
    if feature_mode == "token_stack" and token_mask is not None:
        input_dim += int(token_mask.shape[1])
    return DatasetBundle(
        dataset_name=dataset_name,
        feature_mode=feature_mode,
        input_dim=input_dim,
        features=features,
        targets=targets,
        image_ids=image_ids,
        prompt_ids=prompt_ids,
        box_indices=box_indices,
        matched_gt_indices=matched_gt_indices,
        source_dir=dataset_dir,
        manifest=manifest,
        token_mask=token_mask,
        hidden_size=hidden_size,
        stack_max_tokens=stack_max_tokens,
    )


def split_indices_by_image_id(image_ids: torch.Tensor, val_ratio: float, seed: int) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int]]:
    unique_ids = sorted(set(int(x) for x in image_ids.tolist()))
    if len(unique_ids) < 2:
        raise ValueError("Need at least 2 unique image_ids to create a train/val split.")

    rng = random.Random(seed)
    shuffled = unique_ids[:]
    rng.shuffle(shuffled)

    n_val = max(1, int(math.ceil(len(shuffled) * val_ratio)))
    if n_val >= len(shuffled):
        n_val = len(shuffled) - 1

    val_image_ids = sorted(shuffled[:n_val])
    train_image_ids = sorted(shuffled[n_val:])

    train_set = set(train_image_ids)
    val_set = set(val_image_ids)
    train_mask = torch.tensor([int(x) in train_set for x in image_ids.tolist()], dtype=torch.bool)
    val_mask = torch.tensor([int(x) in val_set for x in image_ids.tolist()], dtype=torch.bool)

    if train_mask.sum().item() == 0 or val_mask.sum().item() == 0:
        raise ValueError("Train/val split by image_id produced an empty partition.")

    train_indices = torch.nonzero(train_mask, as_tuple=False).squeeze(1)
    val_indices = torch.nonzero(val_mask, as_tuple=False).squeeze(1)
    return train_indices, val_indices, train_image_ids, val_image_ids


def compute_norm_stats(features: torch.Tensor, eps: float = 1e-6) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = features.mean(dim=0)
    std = features.std(dim=0, unbiased=False)
    std = torch.clamp(std, min=eps)
    return mean, std


def normalize_features(features: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (features - mean) / std


def build_model_inputs(
    bundle: DatasetBundle,
    features: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    normalized = normalize_features(features, mean, std)
    if bundle.feature_mode == "coord_mean":
        return normalized
    if bundle.feature_mode != "token_stack":
        raise ValueError(f"Unsupported feature_mode={bundle.feature_mode}")
    if bundle.token_mask is None or bundle.hidden_size is None:
        raise ValueError("token_stack mode requires token_mask and hidden_size.")

    token_mask = bundle.token_mask[indices].float()
    expanded_mask = token_mask.repeat_interleave(bundle.hidden_size, dim=1)
    normalized = normalized * expanded_mask
    return torch.cat([normalized, token_mask], dim=1)


def build_dataloader(features: torch.Tensor, targets: torch.Tensor, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(features, targets)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    preds_all: List[torch.Tensor] = []
    targets_all: List[torch.Tensor] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(x)
            loss = criterion(pred, y)
            batch_size = int(x.shape[0])
            total_loss += float(loss.item()) * batch_size
            total_count += batch_size
            preds_all.append(pred.detach().cpu())
            targets_all.append(y.detach().cpu())

    if total_count == 0:
        return {
            "loss": float("nan"),
            "mae": float("nan"),
            "spearman": float("nan"),
            "pearson": float("nan"),
        }

    preds = torch.cat(preds_all, dim=0)
    targets = torch.cat(targets_all, dim=0)
    mae = float(torch.mean(torch.abs(preds - targets)).item())
    preds_list = preds.tolist()
    targets_list = targets.tolist()
    return {
        "loss": float(total_loss / total_count),
        "mae": mae,
        "spearman": spearman(preds_list, targets_list),
        "pearson": pearson(preds_list, targets_list),
    }


def train_one_dataset(
    bundle: DatasetBundle,
    output_dir: str,
    seed: int,
    val_ratio: float,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    hidden_dim: int,
    dropout: float,
    device: torch.device,
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)

    train_idx, val_idx, train_image_ids, val_image_ids = split_indices_by_image_id(
        image_ids=bundle.image_ids,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_features = bundle.features[train_idx].float()
    val_features = bundle.features[val_idx].float()
    train_targets = bundle.targets[train_idx].float()
    val_targets = bundle.targets[val_idx].float()

    mean, std = compute_norm_stats(train_features)
    train_model_inputs = build_model_inputs(bundle, train_features, mean, std, train_idx)
    val_model_inputs = build_model_inputs(bundle, val_features, mean, std, val_idx)

    train_loader = build_dataloader(train_model_inputs, train_targets, batch_size=batch_size, shuffle=True)
    val_loader = build_dataloader(val_model_inputs, val_targets, batch_size=batch_size, shuffle=False)

    model = ValueHeadMLP(input_dim=bundle.input_dim, hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    pretrain_val_metrics = evaluate_model(model, val_loader, criterion, device)
    logger.info(
        "[VAL_INIT] dataset=%s val_loss=%.6f val_mae=%.6f val_spearman=%s val_pearson=%s",
        bundle.dataset_name,
        pretrain_val_metrics["loss"],
        pretrain_val_metrics["mae"],
        f"{pretrain_val_metrics['spearman']:.6f}" if math.isfinite(pretrain_val_metrics["spearman"]) else "nan",
        f"{pretrain_val_metrics['pearson']:.6f}" if math.isfinite(pretrain_val_metrics["pearson"]) else "nan",
    )

    history: List[Dict] = []
    best_state = None
    best_epoch = -1
    best_spearman = float("-inf")
    best_fallback_val_loss = float("inf")
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

            bs = int(x.shape[0])
            train_loss_sum += float(loss.item()) * bs
            train_count += bs

        train_loss = float(train_loss_sum / max(1, train_count))
        val_metrics = evaluate_model(model, val_loader, criterion, device)
        epoch_metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_spearman": val_metrics["spearman"],
            "val_pearson": val_metrics["pearson"],
        }
        history.append(epoch_metrics)
        logger.info(
            "[TRAIN] dataset=%s epoch=%d train_loss=%.6f val_loss=%.6f val_mae=%.6f val_spearman=%s val_pearson=%s",
            bundle.dataset_name,
            epoch,
            train_loss,
            val_metrics["loss"],
            val_metrics["mae"],
            f"{val_metrics['spearman']:.6f}" if math.isfinite(val_metrics["spearman"]) else "nan",
            f"{val_metrics['pearson']:.6f}" if math.isfinite(val_metrics["pearson"]) else "nan",
        )

        current_spearman = val_metrics["spearman"]
        improved = math.isfinite(current_spearman) and current_spearman > best_spearman
        if improved:
            best_spearman = float(current_spearman)
            best_epoch = epoch
            bad_epochs = 0
            best_state = {
                "model_state_dict": model.state_dict(),
                "dataset_name": bundle.dataset_name,
                "input_dim": bundle.input_dim,
                "hidden_dim": hidden_dim,
                "dropout": dropout,
                "feature_mode": bundle.feature_mode,
                "normalization": "zscore",
                "seed": seed,
                "best_epoch": epoch,
                "best_val_spearman": float(current_spearman),
                "hidden_size": bundle.hidden_size,
                "stack_max_tokens": bundle.stack_max_tokens,
            }
            torch.save(best_state, os.path.join(output_dir, "best.pt"))
        else:
            bad_epochs += 1
            if best_state is None and val_metrics["loss"] < best_fallback_val_loss:
                best_fallback_val_loss = float(val_metrics["loss"])
                best_epoch = epoch
                best_state = {
                    "model_state_dict": model.state_dict(),
                    "dataset_name": bundle.dataset_name,
                    "input_dim": bundle.input_dim,
                    "hidden_dim": hidden_dim,
                    "dropout": dropout,
                    "feature_mode": bundle.feature_mode,
                    "normalization": "zscore",
                    "seed": seed,
                    "best_epoch": epoch,
                    "best_val_spearman": None,
                    "best_selection": "fallback_val_loss",
                    "hidden_size": bundle.hidden_size,
                    "stack_max_tokens": bundle.stack_max_tokens,
                }
                torch.save(best_state, os.path.join(output_dir, "best.pt"))

        if bad_epochs >= patience:
            logger.info("[EARLY_STOP] dataset=%s epoch=%d patience=%d", bundle.dataset_name, epoch, patience)
            break

    last_state = {
        "model_state_dict": model.state_dict(),
        "dataset_name": bundle.dataset_name,
        "input_dim": bundle.input_dim,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "feature_mode": bundle.feature_mode,
        "normalization": "zscore",
        "seed": seed,
        "last_epoch": history[-1]["epoch"] if history else 0,
        "hidden_size": bundle.hidden_size,
        "stack_max_tokens": bundle.stack_max_tokens,
    }
    torch.save(last_state, os.path.join(output_dir, "last.pt"))

    if best_state is None:
        best_state = {
            "model_state_dict": model.state_dict(),
            "dataset_name": bundle.dataset_name,
            "input_dim": bundle.input_dim,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "feature_mode": bundle.feature_mode,
            "normalization": "zscore",
            "seed": seed,
            "best_epoch": history[-1]["epoch"] if history else 0,
            "best_val_spearman": None,
            "best_selection": "fallback_last",
            "hidden_size": bundle.hidden_size,
            "stack_max_tokens": bundle.stack_max_tokens,
        }
        best_epoch = best_state["best_epoch"]
        torch.save(best_state, os.path.join(output_dir, "best.pt"))

    norm_stats = {
        "mean": mean,
        "std": std,
        "eps": 1e-6,
        "dataset_name": bundle.dataset_name,
        "feature_mode": bundle.feature_mode,
        "input_dim": bundle.input_dim,
        "seed": seed,
        "hidden_size": bundle.hidden_size,
        "stack_max_tokens": bundle.stack_max_tokens,
    }
    torch.save(norm_stats, os.path.join(output_dir, "norm_stats.pt"))

    split_payload = {
        "dataset_name": bundle.dataset_name,
        "seed": seed,
        "val_ratio": val_ratio,
        "train_image_ids": train_image_ids,
        "val_image_ids": val_image_ids,
        "num_train_rows": int(train_idx.numel()),
        "num_val_rows": int(val_idx.numel()),
        "num_train_images": len(train_image_ids),
        "num_val_images": len(val_image_ids),
    }
    with open(os.path.join(output_dir, "split.json"), "w") as f:
        json.dump(split_payload, f, indent=2)

    metrics_payload = {
        "dataset_name": bundle.dataset_name,
        "feature_mode": bundle.feature_mode,
        "input_dim": bundle.input_dim,
        "hidden_size": bundle.hidden_size,
        "stack_max_tokens": bundle.stack_max_tokens,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "seed": seed,
        "val_ratio": val_ratio,
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "epochs_requested": epochs,
        "epochs_ran": history[-1]["epoch"] if history else 0,
        "patience": patience,
        "pretrain_val": {
            "val_loss": pretrain_val_metrics["loss"],
            "val_mae": pretrain_val_metrics["mae"],
            "val_spearman": pretrain_val_metrics["spearman"] if math.isfinite(pretrain_val_metrics["spearman"]) else None,
            "val_pearson": pretrain_val_metrics["pearson"] if math.isfinite(pretrain_val_metrics["pearson"]) else None,
        },
        "best_epoch": best_epoch,
        "best_val_spearman": best_spearman if math.isfinite(best_spearman) else None,
        "history": history,
    }
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics_payload, f, indent=2)

    train_norm_mean = build_model_inputs(bundle, bundle.features[train_idx].float(), mean, std, train_idx).mean(dim=0)
    logger.info(
        "[NORM] dataset=%s sample_dim_mean_abs=%.6f",
        bundle.dataset_name,
        float(train_norm_mean.abs().mean().item()),
    )

    return {
        "dataset_name": bundle.dataset_name,
        "output_dir": output_dir,
        "best_epoch": best_epoch,
        "best_val_spearman": best_spearman if math.isfinite(best_spearman) else None,
        "num_train_rows": int(train_idx.numel()),
        "num_val_rows": int(val_idx.numel()),
        "num_train_images": len(train_image_ids),
        "num_val_images": len(val_image_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one box value-head MLP per dataset from Stage 1 feature shards.")
    parser.add_argument("--feature_root", type=str, required=True)
    parser.add_argument("--save_dir", type=str, required=True)
    parser.add_argument("--feature_mode", type=str, default="coord_mean", choices=["coord_mean", "token_stack"])
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    set_seed(args.seed)

    device = torch.device(args.device)
    logger.info("Feature root: %s", args.feature_root)
    logger.info("Save dir: %s", args.save_dir)
    logger.info("Feature mode: %s", args.feature_mode)
    logger.info("Device: %s", device)

    dataset_dirs = discover_dataset_dirs(args.feature_root, args.datasets)
    if not dataset_dirs:
        raise FileNotFoundError(f"No dataset directories with manifest.json and shard_*.pt found under {args.feature_root}")
    logger.info("Selected datasets: %s", [os.path.basename(d) for d in dataset_dirs])

    run_name = sanitize_path_component(os.path.basename(os.path.normpath(args.feature_root)))
    run_output_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(run_output_dir, exist_ok=True)

    summaries = []
    for dataset_dir in dataset_dirs:
        dataset_name = os.path.basename(dataset_dir)
        logger.info("[LOAD] dataset=%s dir=%s", dataset_name, dataset_dir)
        bundle = load_dataset_bundle(dataset_dir, args.feature_mode)
        logger.info(
            "[LOAD] dataset=%s rows=%d input_dim=%d",
            dataset_name,
            int(bundle.features.shape[0]),
            int(bundle.input_dim),
        )
        dataset_output_dir = os.path.join(run_output_dir, dataset_name)
        summary = train_one_dataset(
            bundle=bundle,
            output_dir=dataset_output_dir,
            seed=args.seed,
            val_ratio=args.val_ratio,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            device=device,
        )
        summaries.append(summary)

    with open(os.path.join(run_output_dir, "run_summary.json"), "w") as f:
        json.dump(
            {
                "feature_root": args.feature_root,
                "feature_mode": args.feature_mode,
                "seed": args.seed,
                "val_ratio": args.val_ratio,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "patience": args.patience,
                "hidden_dim": args.hidden_dim,
                "dropout": args.dropout,
                "device": str(device),
                "datasets": summaries,
            },
            f,
            indent=2,
        )

    logger.info("Completed Stage 2 training. output_dir=%s datasets=%d", run_output_dir, len(summaries))


if __name__ == "__main__":
    main()
