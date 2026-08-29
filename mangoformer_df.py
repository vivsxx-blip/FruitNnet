"""
================================================================================
MangoFormer-DF : A single-file, from-scratch SOTA pipeline for mango fruit
                 disease classification.
================================================================================
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import torchvision.transforms as T
from PIL import Image, ImageFilter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ---- optional dependencies -------------------------------------------------
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

try:
    from lime import lime_image
    from skimage.segmentation import slic
    HAS_LIME = True
except Exception:
    HAS_LIME = False

try:
    from sklearn.manifold import TSNE
    HAS_TSNE = True
except Exception:
    HAS_TSNE = False


# =============================================================================
# 1. CONFIG
# =============================================================================
@dataclass
class Config:
    exp_name: str = "mangoformer_df"
    seed: int = 42
    deterministic: bool = True

    data_root: str = "/kaggle/input/datasets/warcoder/mangofruitdds/MangoFruitDDS"
    prefer_subdir: str = "SenMangoFruitDDS_original"
    class_names: Optional[List[str]] = None
    img_size: int = 224
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    num_workers: int = 4
    pin_memory: bool = True
    dedup_by_phash: bool = True
    phash_size: int = 8
    group_aware_split: bool = True
    adaptive_median_filter_p: float = 0.0
    compute_dataset_stats: bool = True

    aug_hflip: float = 0.5
    aug_vflip: float = 0.5
    aug_rotation: float = 20.0
    aug_shear: float = 16.0
    aug_scale: Tuple[float, float] = (0.65, 1.0)
    aug_color_jitter: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.04)
    aug_random_erasing: float = 0.25
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 1.0
    mix_prob: float = 0.5

    width_mult: float = 1.0
    stem_channels: int = 24
    stage_channels: Tuple[int, int, int, int] = (32, 64, 96, 160)
    stage_blocks: Tuple[int, int, int, int] = (2, 3, 4, 4)
    transformer_blocks: Tuple[int, int, int, int] = (0, 0, 2, 2)
    attn_heads: int = 4
    head_dim: int = 256
    proj_dim: int = 128
    dropout: float = 0.25
    drop_path: float = 0.1
    use_decision_forest: bool = True
    forest_trees: int = 12
    forest_depth: int = 4
    forest_dropout: float = 0.1

    label_smoothing: float = 0.05
    focal_gamma: float = 1.5
    poly_eps: float = 1.0
    class_balanced_beta: float = 0.999
    aux_loss_weight: float = 0.3
    supcon_weight: float = 0.15
    supcon_temperature: float = 0.1

    epochs: int = 120
    batch_size: int = 32
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 0.05
    warmup_epochs: int = 8
    grad_clip: float = 3.0
    amp: bool = True
    balanced_sampler: bool = True
    early_stop_patience: int = 30
    monitor: str = "balanced_acc"

    tta: bool = True
    temperature_scaling: bool = True
    mc_dropout_passes: int = 20
    xai_samples_per_class: int = 2
    run_gradcam: bool = True
    run_attention_rollout: bool = True
    run_shap: bool = True
    run_lime: bool = True
    run_tsne: bool = True

    out_dir: str = "./outputs/mangoformer_df"
    ckpt_dir: str = "./outputs/mangoformer_df/runnings"
    auto_resume: bool = True
    save_every: int = 1
    log_every: int = 20

    def __post_init__(self) -> None:
        Path(self.out_dir).mkdir(parents=True, exist_ok=True)
        Path(self.ckpt_dir).mkdir(parents=True, exist_ok=True)
        for sub in ("figures", "reports", "xai"):
            (Path(self.out_dir) / sub).mkdir(parents=True, exist_ok=True)

    @property
    def fig_dir(self) -> Path:
        return Path(self.out_dir) / "figures"

    @property
    def report_dir(self) -> Path:
        return Path(self.out_dir) / "reports"

    @property
    def xai_dir(self) -> Path:
        return Path(self.out_dir) / "xai"


# =============================================================================
# 2. UTILITIES
# =============================================================================
def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Logger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str = "") -> None:
        line = str(msg)
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def autocast_ctx(enabled: bool, device: torch.device):
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    enabled = bool(enabled and dev_type == "cuda")
    try:
        return torch.amp.autocast(device_type=dev_type, enabled=enabled)
    except Exception:
        return torch.cuda.amp.autocast(enabled=enabled)


def make_grad_scaler(enabled: bool, device: torch.device):
    enabled = bool(enabled and device.type == "cuda")
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def count_parameters(model: nn.Module) -> Tuple[int, float]:
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    return n, mb


# =============================================================================
# 3. LOSSES
# =============================================================================
def effective_number_weights(counts: Sequence[int], beta: float = 0.999) -> torch.Tensor:
    counts_t = torch.tensor(counts, dtype=torch.float32).clamp(min=1.0)
    eff = 1.0 - torch.pow(beta, counts_t)
    w = (1.0 - beta) / eff
    return w / w.sum() * len(counts)


class ClassBalancedFocalPolyLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        class_counts: Optional[Sequence[int]] = None,
        beta: float = 0.999,
        gamma: float = 1.5,
        poly_eps: float = 1.0,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.poly_eps = poly_eps
        self.ls = label_smoothing
        if class_counts is not None:
            w = effective_number_weights(class_counts, beta)
        else:
            w = torch.ones(num_classes)
        self.register_buffer("weight", w)

    def _to_soft(self, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == 2:
            soft = target.float()
        else:
            soft = F.one_hot(target.long(), self.num_classes).float()
        if self.ls > 0:
            soft = soft * (1.0 - self.ls) + self.ls / self.num_classes
        return soft

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # NOTE ON AMP: log_softmax, exp, pow (**) and sum are all on PyTorch's
        # CUDA-autocast "always run in float32" op list, so they are already
        # numerically safe here without a manual autocast(enabled=False)
        # escape -- which would otherwise force this *entire* block, matmuls
        # included, out of fp16 for no numerical benefit, defeating AMP.
        soft = self._to_soft(target)  # already float32, see _to_soft
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        w = self.weight.to(device=logp.device, dtype=logp.dtype).unsqueeze(0)

        # A fractional power of a negative number yields NaN; clamping the
        # base to >= 0 prevents this regardless of precision.
        focal = torch.clamp(1.0 - p, min=0.0) ** self.gamma
        ce = -(soft.to(logp.dtype) * w * focal * logp).sum(dim=-1)

        pt = (soft.to(logp.dtype) * p).sum(dim=-1).clamp(1e-6, 1.0)
        poly = self.poly_eps * (1.0 - pt)
        return (ce + poly).mean()


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.t = temperature

    def forward(self, feats: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if labels.dim() == 2:
            labels = labels.argmax(dim=-1)
        feats_n = F.normalize(feats, dim=-1)  # normalize is autocast fp32-safe
        sim = feats_n @ feats_n.t() / self.t   # matmul: left on fp16 for speed
        n = feats_n.size(0)
        eye = torch.eye(n, dtype=torch.bool, device=feats_n.device)
        sim = sim.masked_fill(eye, -1e4)
        pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
        if not pos.any():
            return feats_n.sum() * 0.0

        # Manual, autocast-safe log-sum-exp: torch.logsumexp itself is not on
        # autocast's fp32 allowlist, but exp/sum/log individually are, so
        # this hand-rolled version is guaranteed fp32-accurate under AMP
        # without disabling autocast for the surrounding matmul above.
        m = sim.max(dim=-1, keepdim=True).values
        logprob = sim - m - (sim - m).exp().sum(dim=-1, keepdim=True).log()

        valid = pos.sum(1) > 0
        if not valid.any():
            return feats_n.sum() * 0.0

        per = (logprob * pos).sum(1) / pos.sum(1).clamp(min=1)
        return -per[valid].mean()


class CompositeLoss(nn.Module):
    def __init__(self, cfg: Config, class_counts: Sequence[int], num_classes: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.cls = ClassBalancedFocalPolyLoss(
            num_classes=num_classes,
            class_counts=class_counts,
            beta=cfg.class_balanced_beta,
            gamma=cfg.focal_gamma,
            poly_eps=cfg.poly_eps,
            label_smoothing=cfg.label_smoothing,
        )
        self.supcon = SupConLoss(cfg.supcon_temperature)

    def forward(self, out: Dict[str, torch.Tensor], target: torch.Tensor) -> Dict[str, torch.Tensor]:
        loss_main = self.cls(out["logits"], target)
        total = loss_main
        parts = {"main": loss_main.detach()}
        if "aux_logits" in out and self.cfg.aux_loss_weight > 0:
            la = self.cls(out["aux_logits"], target)
            total = total + self.cfg.aux_loss_weight * la
            parts["aux"] = la.detach()
        if "proj" in out and self.cfg.supcon_weight > 0:
            ls = self.supcon(out["proj"], target)
            total = total + self.cfg.supcon_weight * ls
            parts["supcon"] = ls.detach()
        parts["total"] = total.detach()
        return {"loss": total, **parts}


# =============================================================================
# 4. DATASET
# =============================================================================
def _average_hash(path: Path, size: int = 8) -> str:
    try:
        im = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.float32)
        bits = (a > a.mean()).flatten().astype(np.uint8)
        return "".join(str(b) for b in bits)
    except Exception:
        return hashlib.md5(str(path).encode()).hexdigest()


class AdaptiveMedianFilter:
    def __init__(self, p: float = 0.25, max_size: int = 5) -> None:
        self.p = p
        self.max_size = max_size

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p <= 0 or random.random() > self.p:
            return img
        k = random.choice([3, 5][: max(1, self.max_size // 2)])
        return img.filter(ImageFilter.MedianFilter(size=k))


class MangoDiseaseDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[str, int]],
        class_names: List[str],
        transform,
        return_path: bool = False,
    ) -> None:
        self.items = items
        self.class_names = class_names
        self.transform = transform
        self.return_path = return_path

    def __len__(self) -> int:
        return len(self.items)

    def class_counts(self) -> List[int]:
        counts = [0] * len(self.class_names)
        for _, y in self.items:
            counts[y] += 1
        return counts

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        x = self.transform(img)
        if self.return_path:
            return x, label, path
        return x, label


class DataModule:
    def __init__(self, cfg: Config, log: Logger) -> None:
        self.cfg = cfg
        self.log = log
        self.class_names: List[str] = []
        self.records: List[Dict[str, Any]] = []
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        self.splits: Dict[str, List[Tuple[str, int]]] = {}

    def _resolve_root(self) -> Optional[Path]:
        root = Path(self.cfg.data_root)
        if not root.exists():
            return None
        cands = [root / self.cfg.prefer_subdir, root]
        cands += sorted(p for p in root.glob("*") if p.is_dir())
        for c in cands:
            if not c.is_dir():
                continue
            subdirs = [d for d in sorted(c.iterdir()) if d.is_dir()]
            if len(subdirs) >= 2 and any(
                any(d.glob(ext) for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"))
                for d in subdirs
            ):
                return c
            for d in subdirs:
                inner = [x for x in sorted(d.iterdir()) if x.is_dir()]
                if len(inner) >= 2 and any(
                    any(x.glob(ext) for ext in ("*.jpg", "*.jpeg", "*.png")) for x in inner
                ):
                    return d
        return None

    def scan(self) -> None:
        root = self._resolve_root()
        if root is None:
            self.log(f"ERROR: Dataset not found under {self.cfg.data_root}.")
            raise FileNotFoundError(f"Missing dataset at {self.cfg.data_root}")

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        folders = [d for d in sorted(root.iterdir()) if d.is_dir()]
        names = [d.name for d in folders]
        if self.cfg.class_names:
            names = [n for n in self.cfg.class_names if n in names]
        self.class_names = names
        self.log(f"[data] root = {root.name}  |  classes = {self.class_names}")

        for ci, cname in enumerate(self.class_names):
            files = [p for p in sorted((root / cname).rglob("*")) if p.suffix.lower() in exts]
            for p in files:
                self.records.append({"path": str(p), "label": ci, "group": str(p)})

        if not self.records:
            raise RuntimeError("No valid images found.")

        if self.cfg.dedup_by_phash:
            buckets: Dict[str, str] = {}
            dups = 0
            for r in tqdm(self.records, desc="[data] perceptual hashing", leave=False):
                h = f"{r['label']}_{_average_hash(Path(r['path']), self.cfg.phash_size)}"
                if h in buckets:
                    dups += 1
                else:
                    buckets[h] = r["path"]
                r["group"] = buckets[h]
            self.log(f"[data] {len(self.records)} images, {dups} near-duplicates grouped "
                     f"({len(set(r['group'] for r in self.records))} unique groups)")

    def _group_split(self, records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            key = r["group"] if self.cfg.group_aware_split else r["path"]
            groups.setdefault(key, []).append(r)
        gkeys = sorted(groups)
        glabels = np.array([groups[g][0]["label"] for g in gkeys])

        def stratify_or_none(labels: np.ndarray) -> Optional[np.ndarray]:
            return labels if len(labels) and int(np.bincount(labels).min()) >= 3 else None

        tr_g, te_g = train_test_split(
            gkeys, test_size=self.cfg.test_ratio, random_state=self.cfg.seed,
            stratify=stratify_or_none(glabels)
        )

        tr_lab = np.array([groups[g][0]["label"] for g in tr_g])
        val_frac = float(min(max(self.cfg.val_ratio / (1.0 - self.cfg.test_ratio), 0.05), 0.4))
        tr_g, va_g = train_test_split(
            tr_g, test_size=val_frac, random_state=self.cfg.seed,
            stratify=stratify_or_none(tr_lab)
        )
        out = {}
        for name, keys in (("train", tr_g), ("val", va_g), ("test", te_g)):
            rs: List[Dict[str, Any]] = []
            for g in keys:
                rs.extend(groups[g])
            out[name] = rs
        return out

    def _train_tf(self, size: int):
        cj = self.cfg.aug_color_jitter
        return T.Compose([
            AdaptiveMedianFilter(self.cfg.adaptive_median_filter_p),
            T.RandomResizedCrop(size, scale=self.cfg.aug_scale, ratio=(0.85, 1.18)),
            T.RandomHorizontalFlip(self.cfg.aug_hflip),
            T.RandomVerticalFlip(self.cfg.aug_vflip),
            T.RandomAffine(degrees=self.cfg.aug_rotation, shear=self.cfg.aug_shear,
                           translate=(0.05, 0.05), fill=255),
            T.ColorJitter(brightness=cj[0], contrast=cj[1], saturation=cj[2], hue=cj[3]),
            T.ToTensor(),
            T.Normalize(self.mean, self.std),
            T.RandomErasing(p=self.cfg.aug_random_erasing, scale=(0.02, 0.12), value=0.0),
        ])

    def _eval_tf(self, size: int):
        short = max(size + 32, int(round(size * 256 / 224)))
        return T.Compose([
            T.Resize(short),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(self.mean, self.std),
        ])

    def _estimate_stats(self, items: List[Tuple[str, int]], size: int) -> None:
        sub = items if len(items) <= 400 else random.Random(self.cfg.seed).sample(items, 400)
        tf = T.Compose([T.Resize((size, size)), T.ToTensor()])
        s = torch.zeros(3)
        ss = torch.zeros(3)
        n = 0
        for p, _ in tqdm(sub, desc="[data] channel stats", leave=False):
            x = tf(Image.open(p).convert("RGB")).view(3, -1)
            s += x.mean(1)
            ss += (x ** 2).mean(1)
            n += 1
        mean = s / n
        std = (ss / n - mean ** 2).clamp(min=1e-6).sqrt()
        self.mean = tuple(round(float(v), 4) for v in mean)
        self.std = tuple(round(float(v), 4) for v in std)
        self.log(f"[data] channel mean={self.mean} std={self.std}")

    def setup(self, img_size: Optional[int] = None) -> None:
        if not self.records:
            self.scan()
        size = img_size or self.cfg.img_size
        split_recs = self._group_split(self.records)
        self.splits = {
            k: [(r["path"], r["label"]) for r in v] for k, v in split_recs.items()
        }
        if self.cfg.compute_dataset_stats:
            self._estimate_stats(self.splits["train"], size)

        self.train_ds = MangoDiseaseDataset(self.splits["train"], self.class_names,
                                            self._train_tf(size))
        self.val_ds = MangoDiseaseDataset(self.splits["val"], self.class_names,
                                          self._eval_tf(size))
        self.test_ds = MangoDiseaseDataset(self.splits["test"], self.class_names,
                                           self._eval_tf(size), return_path=True)

        counts = self.train_ds.class_counts()
        self.log("[data] split sizes  train/val/test = "
                 f"{len(self.train_ds)}/{len(self.val_ds)}/{len(self.test_ds)}")
        for i, c in enumerate(self.class_names):
            self.log(f"        {c:<18s} train={counts[i]:4d} "
                     f"val={self.val_ds.class_counts()[i]:4d} "
                     f"test={self.test_ds.class_counts()[i]:4d}")
        self._assert_no_leak()

    def _assert_no_leak(self) -> None:
        tr = set(p for p, _ in self.splits["train"])
        va = set(p for p, _ in self.splits["val"])
        te = set(p for p, _ in self.splits["test"])
        assert not (tr & va) and not (tr & te) and not (va & te), "split overlap!"

    def loaders(self, batch_size: Optional[int] = None) -> Dict[str, DataLoader]:
        bs = batch_size or self.cfg.batch_size
        g = torch.Generator()
        g.manual_seed(self.cfg.seed)
        if self.cfg.balanced_sampler:
            counts = np.array(self.train_ds.class_counts(), dtype=np.float64)
            w = 1.0 / np.clip(counts, 1, None)
            sample_w = [w[y] for _, y in self.train_ds.items]
            sampler = WeightedRandomSampler(sample_w, len(sample_w), replacement=True,
                                            generator=g)
            shuffle = False
        else:
            sampler, shuffle = None, True
        common = dict(num_workers=self.cfg.num_workers, pin_memory=self.cfg.pin_memory,
                      worker_init_fn=seed_worker, persistent_workers=self.cfg.num_workers > 0)
        return {
            "train": DataLoader(self.train_ds, batch_size=bs, sampler=sampler,
                                shuffle=shuffle, drop_last=len(self.train_ds) > bs,
                                generator=g, **common),
            "val": DataLoader(self.val_ds, batch_size=bs, shuffle=False, **common),
            "test": DataLoader(self.test_ds, batch_size=bs, shuffle=False, **common),
        }


# ---- mixup / cutmix ---------------------------------------------------------
def one_hot(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(target.long(), num_classes).float()


def mix_batch(x: torch.Tensor, y: torch.Tensor, num_classes: int,
              cfg: Config) -> Tuple[torch.Tensor, torch.Tensor]:
    y_soft = one_hot(y, num_classes)
    if random.random() > cfg.mix_prob or x.size(0) < 2:
        return x, y_soft
    perm = torch.randperm(x.size(0), device=x.device)
    if random.random() < 0.5 and cfg.mixup_alpha > 0:
        lam = float(np.random.beta(cfg.mixup_alpha, cfg.mixup_alpha))
        x = lam * x + (1 - lam) * x[perm]
    elif cfg.cutmix_alpha > 0:
        lam = float(np.random.beta(cfg.cutmix_alpha, cfg.cutmix_alpha))
        h, w = x.shape[-2:]
        rh, rw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = random.randint(0, h - 1), random.randint(0, w - 1)
        y1, y2 = max(cy - rh // 2, 0), min(cy + rh // 2, h)
        x1, x2 = max(cx - rw // 2, 0), min(cx + rw // 2, w)
        x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        lam = 1.0 - ((y2 - y1) * (x2 - x1) / (h * w))
    else:
        return x, y_soft
    return x, lam * y_soft + (1 - lam) * y_soft[perm]

# =============================================================================
# 5. MODEL (Novel Dual-Branch Architecture with FiLM Spatial-LSTM Router)
# =============================================================================
class DropPath(nn.Module):
    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.dim() - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class SEModule(nn.Module):
    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = F.hardsigmoid(self.fc2(s), inplace=True)
        return x * s


class MBConv(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, expand: int = 4,
                 kernel: int = 3, use_se: bool = True, drop_path: float = 0.0) -> None:
        super().__init__()
        mid = int(round(cin * expand))
        self.use_res = stride == 1 and cin == cout
        layers: List[nn.Module] = []
        if expand != 1:
            layers += [nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.Hardswish(True)]
        layers += [
            nn.Conv2d(mid, mid, kernel, stride, kernel // 2, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.Hardswish(True),
        ]
        if use_se:
            layers.append(SEModule(mid))
        layers += [nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout)]
        self.block = nn.Sequential(*layers)
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + self.dp(out) if self.use_res else out


# =============================================================================
# NOVEL CONCEPT 1: Dual-Stream Synergistic Morphological Cross-FiLM Block
# =============================================================================
class LocalMorphologicalAttention(nn.Module):
    """
    Branch 1: Captures fine-grained local lesion boundaries and morphological variations
    using a multi-scale spatial receptive filter with residual gating.
    """
    def __init__(self, dim: int, drop: float = 0.0):
        super().__init__()
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.Hardswish(True),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid()
        )
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(dim)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.spatial_gate(x)
        out = self.drop(self.norm(self.proj(x * gate)))
        return x + out  # Residual connection


class AnomalyDeviationAttention(nn.Module):
    """
    Branch 2: Robust-Prototype Deviation Gating (RPDG).

    Standard self-attention (with or without an entropy gate bolted on)
    asks "which other tokens does this token resemble". That is the wrong
    question for lesion classification: disease is a *minority* deviation
    against a *majority* healthy-tissue appearance, so this module instead
    asks "how far does this token sit from what 'healthy' looks like on
    this fruit". Concretely:

      1. Estimate a robust "healthy-tissue" prototype per image via a few
         steps of Weiszfeld's geometric-median iteration -- a classical
         robust-statistics estimator that is provably resistant to a
         minority of outlier (lesion) tokens skewing it, unlike a plain
         mean or a softmax-weighted pool (both of which a large, high-
         contrast lesion can dominate).
      2. Score every token by its Euclidean deviation from that prototype:
         a direct, interpretable "how diseased does this patch look"
         signal, turned into a per-token gate.
      3. Use that gate to pull each token toward a deviation-weighted
         "lesion context" direction -- anomalous tokens get reinforced
         toward the image's shared lesion signature, near-baseline tokens
         are left alone.

    No token ever computes a pairwise N x N similarity with any other
    token: this is O(N) per iteration, not O(N^2), needs no softmax over
    N, and every primitive it touches (norm, clamp, reciprocal, sigmoid,
    weighted sum) is bounded by construction -- so it runs safely under
    AMP with no manual fp32 opt-out anywhere in this module.

    Channels are split into `heads` independent groups, each estimating
    its own robust prototype: multi-head diversity, but each group learns
    a different notion of "what typical looks like" rather than a
    different similarity subspace.
    """
    def __init__(self, dim: int, heads: int = 4, drop: float = 0.0, iters: int = 3):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.heads = heads
        self.head_dim = dim // heads
        self.iters = iters
        self.score = nn.Linear(self.head_dim, 1)
        self.dist_scale = nn.Parameter(torch.ones(heads))
        self.context_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(drop)
        self.attn_map: Optional[torch.Tensor] = None
        self.store_attn = False

    def _robust_prototype(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, heads, N, head_dim) -> prototype r: (B, heads, 1, head_dim)
        r = x.mean(dim=2, keepdim=True)
        for _ in range(self.iters):
            d = torch.linalg.vector_norm(x - r, dim=-1, keepdim=True)  # (B,heads,N,1)
            # Weiszfeld reciprocal-distance weight; the 0.05 floor caps the
            # max weight at 20 so a near-exact match to the current estimate
            # can never dominate the re-weighted sum (bounded, AMP-safe).
            w = 1.0 / torch.clamp(d, min=0.05)
            w = w / w.sum(dim=2, keepdim=True).clamp(min=1e-6)
            r = (w * x).sum(dim=2, keepdim=True)
        return r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        xh = x.view(B, N, self.heads, self.head_dim).transpose(1, 2)  # (B,heads,N,hd)

        r = self._robust_prototype(xh)  # (B, heads, 1, hd) robust "healthy" baseline
        deviation = torch.linalg.vector_norm(xh - r, dim=-1)  # (B, heads, N), >= 0

        gate_logit = self.score(xh - r).squeeze(-1) + self.dist_scale.view(1, -1, 1) * deviation
        gate = torch.sigmoid(gate_logit)  # (B, heads, N) in (0, 1); sigmoid is bounded, fp16-safe

        if self.store_attn:
            self.attn_map = gate.mean(dim=1).detach()  # (B, N) interpretable anomaly map

        gate_u = gate.unsqueeze(-1)  # (B, heads, N, 1)
        lesion_ctx = (gate_u * xh).sum(dim=2) / gate_u.sum(dim=2).clamp(min=1e-4)  # (B,heads,hd)
        lesion_ctx = lesion_ctx.unsqueeze(2) - r  # lesion signature relative to the baseline

        refined = xh + gate_u * lesion_ctx  # anomalous tokens pulled toward the shared signature
        refined = refined.transpose(1, 2).reshape(B, N, C)
        return self.drop(self.context_proj(refined))


class DualBranchFiLMStage(nn.Module):
    """
    Synergistic stage housing:
    (1) Local morphological branch with residual connection
    (2) Global Robust-Prototype Deviation Gating branch (see
        AnomalyDeviationAttention) -- not attention, no pairwise NxN map
    (3) Cross-Branch FiLM conditioning (Global modulates Local features)
    """
    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 2.0,
                 drop: float = 0.0, drop_path: float = 0.0) -> None:
        super().__init__()
        # Local Branch
        self.local_branch = LocalMorphologicalAttention(dim, drop=drop)

        # Global Branch
        self.global_norm1 = nn.LayerNorm(dim)
        self.deviation_branch = AnomalyDeviationAttention(dim, heads=heads, drop=drop)
        self.global_norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.global_mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop)
        )

        # FiLM Generator: Global context modulates local branch representations.
        # tanh-bounded (see forward()) so gamma/beta cannot grow unbounded
        # across stacked stages -- an unbounded modulation here was the
        # source of exploding activations that silently poisoned BatchNorm
        # running statistics (BN's EMA update happens in forward() itself,
        # so it is never protected by AMP's inf/nan grad-skip logic), which
        # is exactly what produced a permanently NaN validation loss.
        self.film_gen = nn.Linear(dim, dim * 2)

        self.dp = DropPath(drop_path)
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.Hardswish(True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        b, c, h, w = x.shape

        # Local Feature Extraction (with residual connection)
        x_local = self.local_branch(x)  # (B, C, H, W)

        # Global Feature Extraction
        tok = x.flatten(2).transpose(1, 2)  # (B, HW, C)
        tok = tok + self.dp(self.deviation_branch(self.global_norm1(tok)))
        tok = tok + self.dp(self.global_mlp(self.global_norm2(tok)))
        x_global = tok.transpose(1, 2).reshape(b, c, h, w)  # (B, C, H, W)

        # Cross-Branch FiLM Modulation
        global_summary = tok.mean(dim=1)  # (B, C)
        film_params = self.film_gen(global_summary)  # (B, 2*C)
        gamma_raw, beta_raw = film_params.chunk(2, dim=-1)
        gamma = torch.tanh(gamma_raw).view(b, c, 1, 1)  # bounded to (-1, 1)
        beta = torch.tanh(beta_raw).view(b, c, 1, 1)    # bounded to (-1, 1)

        # Feature-wise Linear Modulation of local representations using global
        # state. (1 + gamma) in (0, 2): local features can be fully
        # suppressed or at most doubled, never blown up -- keeps the residual
        # stream numerically stable across stacked stages irrespective of
        # learning rate or training stage.
        x_local_modulated = (1.0 + gamma) * x_local + beta

        # Fusion of both branches
        out = self.fusion(torch.cat([x_local_modulated, x_global], dim=1))
        return res + self.dp(out)


# =============================================================================
# NOVEL CONCEPT 2: FiLM-Modulated Spatial-Gated Expert Router (FM-SGER)
# =============================================================================
class SoftDecisionForest(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, n_trees: int = 12, depth: int = 4,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.n_trees = n_trees
        self.depth = depth
        self.n_inner = 2 ** depth - 1
        self.n_leaf = 2 ** depth
        self.num_classes = num_classes
        self.feature_drop = nn.Dropout(dropout)
        self.decision = nn.Conv1d(in_dim * n_trees, self.n_inner * n_trees, 1,
                                  groups=n_trees, bias=True)
        self.leaf_logits = nn.Parameter(torch.randn(n_trees, self.n_leaf, num_classes) * 0.01)
        self.tree_weight = nn.Parameter(torch.zeros(n_trees))
        self._register_routing()

    def _register_routing(self) -> None:
        paths = []
        for leaf in range(self.n_leaf):
            node = 0
            path = []
            for d in range(self.depth):
                bit = (leaf >> (self.depth - 1 - d)) & 1
                path.append((node, bit))
                node = 2 * node + 1 + bit
            paths.append(path)
        idx = torch.zeros(self.n_leaf, self.depth, dtype=torch.long)
        go_right = torch.zeros(self.n_leaf, self.depth)
        for i, path in enumerate(paths):
            for d, (node, bit) in enumerate(path):
                idx[i, d] = node
                go_right[i, d] = float(bit)
        self.register_buffer("leaf_node_idx", idx)
        self.register_buffer("leaf_go_right", go_right)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # NOTE ON AMP: this used to compute pr = sigmoid(logits), clamp it
        # away from {0, 1} with a +-1e-6 epsilon, then take log(pr) /
        # log(1-pr). That clamp is fragile under reduced precision: bf16's
        # spacing near 1.0 is ~0.0078 and fp16's is ~0.001, both far coarser
        # than 1e-6, so a saturated sigmoid output silently rounds straight
        # back to exactly 0.0 or 1.0 *before* the epsilon is even applied --
        # log() then sees an exact zero and its backward pass (d/dx log(x)
        # = 1/x) produces inf/nan. Computing log(step) directly from the raw
        # logits via the standard stable identity log(sigmoid(z)) =
        # -softplus(-z) sidesteps the problem entirely: no probability is
        # ever materialized near the {0,1} boundary in the first place, and
        # softplus is on autocast's "always fp32" op list, so it is accurate
        # under AMP with no manual escape needed. The Conv1d decision
        # network itself is left free to run at fp16 for speed.
        b = feat.size(0)
        f = self.feature_drop(feat)
        f = f.unsqueeze(1).repeat(1, self.n_trees, 1).reshape(b, -1, 1)

        z = self.decision(f).reshape(b, self.n_trees, self.n_inner)

        node_idx = self.leaf_node_idx.view(1, 1, self.n_leaf, self.depth).expand(
            b, self.n_trees, self.n_leaf, self.depth)
        z_leaf = torch.gather(z.unsqueeze(2).expand(b, self.n_trees, self.n_leaf, self.n_inner),
                              3, node_idx)
        right = self.leaf_go_right.view(1, 1, self.n_leaf, self.depth)

        log_step = right * (-F.softplus(-z_leaf)) + (1.0 - right) * (-F.softplus(z_leaf))
        mu = log_step.sum(-1).exp()

        leaf_p = F.softmax(self.leaf_logits, dim=-1).unsqueeze(0)
        tree_out = (mu.unsqueeze(-1) * leaf_p).sum(2)
        w = F.softmax(self.tree_weight, dim=0).view(1, -1, 1)
        prob = (tree_out * w).sum(1)

        return (prob + 1e-8).log()


class SpatialGatedMixer(nn.Module):
    """
    Parallel, fully-convolutional replacement for a sequential BiLSTM
    spatial encoder. A raster-flattened LSTM only ever treats left/right
    neighbors in the flattened sequence as "close" -- row wrap-around
    breaks true 2D adjacency across the top/bottom of the feature map --
    and cuDNN's LSTM kernels are cast to fp16 under AMP by design, with no
    numerical safety net comparable to autocast's fp32 allowlist for
    log/softmax/etc. A depthwise conv instead operates directly on the
    real (H, W) grid, so it respects genuine spatial adjacency in every
    direction, carries no scan-order-dependent hidden state that can
    drift, and its only ops (conv, batchnorm, sigmoid) are exactly the
    ones AMP fp16 already accelerates safely.
    """
    def __init__(self, in_dim: int, hidden_dim: int, drop: float = 0.0) -> None:
        super().__init__()
        self.in_proj = nn.Conv2d(in_dim, hidden_dim, 1, bias=False)
        self.dw = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=5, padding=2,
                            groups=hidden_dim, bias=False)
        self.norm = nn.BatchNorm2d(hidden_dim)
        self.act = nn.Hardswish(True)
        self.gate_proj = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.drop = nn.Dropout2d(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(x)
        ctx = self.act(self.norm(self.dw(x)))
        gate = torch.sigmoid(self.gate_proj(ctx))  # bounded, fp16-safe
        return self.drop(gate * ctx + (1.0 - gate) * x)


class SpatialGatedExpertRouter(nn.Module):
    """
    Preserves unpooled structural feature maps' spatial topology through a
    SpatialGatedMixer (see its docstring for why this replaces a
    sequential BiLSTM), attention-pools the resulting grid, and routes to
    dual distinct experts (Linear vs Decision Forest) conditioned via
    tanh-bounded FiLM.
    """
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.mixer = SpatialGatedMixer(in_dim, hidden_dim, drop=cfg.dropout * 0.3)
        self.pool_score = nn.Conv2d(hidden_dim, 1, 1)

        # FiLM generators for Expert A & Expert B
        self.film_linear = nn.Linear(hidden_dim, hidden_dim * 2)
        self.film_forest = nn.Linear(hidden_dim, hidden_dim * 2)

        self.dropout = nn.Dropout(cfg.dropout)

        # Expert A (Linear Head)
        self.expert_linear = nn.Linear(hidden_dim, num_classes)

        # Expert B (Differentiable Soft Forest Head)
        self.expert_forest = SoftDecisionForest(hidden_dim, num_classes,
                                                cfg.forest_trees, cfg.forest_depth,
                                                cfg.forest_dropout) if cfg.use_decision_forest else None

        # Dynamic Routing Gate
        self.gate = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor):
        b, c, h, w = x.shape

        # Spatial topology preserved throughout: no flatten-to-sequence
        # step, so there is no scan order to be sensitive to at all.
        ctx = self.mixer(x)  # (B, hidden_dim, H, W)

        # Content-aware attention pooling directly over the spatial grid
        scores = self.pool_score(ctx).flatten(2)     # (B, 1, H*W)
        weights = F.softmax(scores, dim=-1)            # autocast fp32-safe
        feat = (ctx.flatten(2) * weights).sum(dim=-1)  # (B, hidden_dim)

        fd = self.dropout(feat)

        # FiLM Conditioning of Expert Representations (tanh-bounded -- see
        # DualBranchFiLMStage docstring for why unbounded FiLM is unsafe here)
        gamma_l, beta_l = self.film_linear(fd).chunk(2, dim=-1)
        feat_linear = (1.0 + torch.tanh(gamma_l)) * fd + torch.tanh(beta_l)

        lin_logits = self.expert_linear(feat_linear)

        if self.expert_forest is not None:
            gamma_f, beta_f = self.film_forest(fd).chunk(2, dim=-1)
            feat_forest = (1.0 + torch.tanh(gamma_f)) * fd + torch.tanh(beta_f)

            # Single forest forward pass, reused for both the mixed logits
            # and the returned forest_logp -- the original code called the
            # forest twice with independent dropout masks, so the logits
            # actually used for prediction and the ones reported/exposed
            # for downstream use were silently inconsistent with each other.
            forest_logp = self.expert_forest(feat_forest)

            gate_weights = F.softmax(self.gate(fd), dim=-1)
            lin_p = F.softmax(lin_logits, dim=-1)
            for_p = forest_logp.exp()

            # Modulated Mixture of Experts Probability Fusion (+1e-8 ensures log safety)
            mixed_p = gate_weights[:, 0:1] * lin_p + gate_weights[:, 1:2] * for_p
            logits = (mixed_p + 1e-8).log()
        else:
            logits = lin_logits
            forest_logp = None

        return logits, feat, lin_logits, forest_logp


class MangoFormerDF(nn.Module):
    def __init__(self, cfg: Config, num_classes: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes

        def wide(c: int) -> int:
            return max(8, int(round(c * cfg.width_mult / 8) * 8))

        cs = [wide(c) for c in cfg.stage_channels]
        stem_c = wide(cfg.stem_channels)
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_c, 3, 2, 1, bias=False),
            nn.BatchNorm2d(stem_c),
            nn.Hardswish(True),
        )

        total_blocks = sum(cfg.stage_blocks) + sum(cfg.transformer_blocks)
        dp_rates = np.linspace(0, cfg.drop_path, max(total_blocks, 1)).tolist()
        k = 0
        stages: List[nn.Module] = []
        cin = stem_c
        for si in range(4):
            blocks: List[nn.Module] = []
            for bi in range(cfg.stage_blocks[si]):
                stride = 2 if bi == 0 else 1
                blocks.append(MBConv(cin if bi == 0 else cs[si], cs[si], stride=stride,
                                     expand=4 if si < 2 else 6,
                                     kernel=3 if si < 2 else 5,
                                     use_se=True, drop_path=dp_rates[k]))
                k += 1
            for _ in range(cfg.transformer_blocks[si]):
                # Employs Novel Dual-Branch FiLM Stages for Stages 3 & 4
                blocks.append(DualBranchFiLMStage(cs[si], heads=cfg.attn_heads,
                                                  drop=cfg.dropout * 0.4,
                                                  drop_path=dp_rates[k]))
                k += 1
            cin = cs[si]
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)

        self.head_conv = nn.Sequential(
            nn.Conv2d(cs[-1], cfg.head_dim, 1, bias=False),
            nn.BatchNorm2d(cfg.head_dim),
            nn.Hardswish(True),
        )

        # Spatial unpooled data mapped strictly into Expert Router
        self.router = SpatialGatedExpertRouter(in_dim=cfg.head_dim, hidden_dim=cfg.head_dim,
                                               num_classes=num_classes, cfg=cfg)

        self.aux = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(cs[2], num_classes))
        self.proj = nn.Sequential(nn.Linear(cfg.head_dim, cfg.head_dim), nn.GELU(),
                                  nn.Linear(cfg.head_dim, cfg.proj_dim))
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def set_store_attn(self, flag: bool) -> None:
        for m in self.modules():
            if isinstance(m, AnomalyDeviationAttention):
                m.store_attn = flag
                if not flag:
                    m.attn_map = None

    def attention_maps(self) -> List[torch.Tensor]:
        return [m.attn_map for m in self.modules() if isinstance(m, AnomalyDeviationAttention) and m.attn_map is not None]

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.head_conv

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        aux_feat = None
        for i, st in enumerate(self.stages):
            x = st(x)
            if i == 2:
                aux_feat = x
        fmap = self.head_conv(x)
        return fmap, aux_feat

    def forward(self, x: torch.Tensor, return_dict: bool = True):
        fmap, aux_feat = self.forward_features(x)

        logits, feat, lin_logits, forest_logp = self.router(fmap)

        if not return_dict:
            return logits

        out = {"logits": logits, "feat": feat, "linear_logits": lin_logits,
               "proj": self.proj(feat)}
        if forest_logp is not None:
            out["forest_logits"] = forest_logp
        if aux_feat is not None:
            out["aux_logits"] = self.aux(aux_feat)
        return out


# =============================================================================
# 6. TRAINER
# =============================================================================
class Trainer:
    def __init__(self, cfg: Config, model: nn.Module, loaders: Dict[str, DataLoader],
                 class_names: List[str], log: Logger, device: torch.device,
                 tag: str = "main", epochs: Optional[int] = None,
                 lr: Optional[float] = None, use_mix: bool = True) -> None:
        self.cfg = cfg
        self.tag = tag
        self.log = log
        self.device = device
        self.model = model.to(device)
        self.loaders = loaders
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.epochs = epochs or cfg.epochs
        self.use_mix = use_mix

        counts = loaders["train"].dataset.class_counts()
        self.criterion = CompositeLoss(cfg, counts, self.num_classes).to(device)

        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim <= 1 or "gate" in n or "film" in n:
                no_decay.append(p)
            else:
                decay.append(p)

        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": cfg.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=lr or cfg.lr, betas=(0.9, 0.999),
        )
        self.base_lr = lr or cfg.lr
        self.scaler = make_grad_scaler(cfg.amp, device)

        self.start_epoch = 0
        self.best_metric = -np.inf
        self.best_epoch = -1
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
            "val_balanced_acc": [], "val_f1": [], "lr": [],
        }
        self.ckpt_last = Path(cfg.ckpt_dir) / f"{tag}_last.pt"
        self.ckpt_best = Path(cfg.ckpt_dir) / f"{tag}_best.pt"
        if cfg.auto_resume:
            self._maybe_resume()

    def _lr_at(self, epoch: int, step: int, steps_per_epoch: int) -> float:
        cfg = self.cfg
        t = epoch + step / max(steps_per_epoch, 1)
        if t < cfg.warmup_epochs:
            return self.base_lr * (t + 1e-8) / max(cfg.warmup_epochs, 1e-8)
        prog = (t - cfg.warmup_epochs) / max(self.epochs - cfg.warmup_epochs, 1e-8)
        prog = min(max(prog, 0.0), 1.0)
        return cfg.min_lr + 0.5 * (self.base_lr - cfg.min_lr) * (1 + math.cos(math.pi * prog))

    def _state(self, epoch: int) -> Dict[str, Any]:
        return {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "history": self.history,
            "class_names": self.class_names,
            "config": asdict(self.cfg),
        }

    def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        torch.save(self._state(epoch), self.ckpt_last)
        if is_best:
            shutil.copyfile(self.ckpt_last, self.ckpt_best)

    def load_checkpoint(self, path: Path, strict: bool = True) -> Dict[str, Any]:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"], strict=strict)
        return ck

    def _maybe_resume(self) -> None:
        if not self.ckpt_last.exists():
            return
        try:
            ck = self.load_checkpoint(self.ckpt_last)
            self.optimizer.load_state_dict(ck["optimizer"])
            try:
                self.scaler.load_state_dict(ck["scaler"])
            except Exception:
                pass
            self.start_epoch = int(ck["epoch"]) + 1
            self.best_metric = float(ck.get("best_metric", -np.inf))
            self.best_epoch = int(ck.get("best_epoch", -1))
            self.history = ck.get("history", self.history)
            self.log(f"[{self.tag}] auto-resumed from epoch {self.start_epoch} "
                     f"(best {self.cfg.monitor}={self.best_metric:.4f})")
        except Exception as e:
            self.log(f"[{self.tag}] resume failed ({e}); starting fresh.")

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        loader = self.loaders["train"]
        n_steps = len(loader)
        tot_loss, seen, correct = 0.0, 0, 0
        pbar = tqdm(loader, desc=f"[{self.tag}] epoch {epoch + 1}/{self.epochs}", leave=False)
        for step, (x, y) in enumerate(pbar):
            lr_now = self._lr_at(epoch, step, n_steps)
            for g in self.optimizer.param_groups:
                g["lr"] = lr_now
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            y_hard = y.clone()
            if self.use_mix:
                x, y_t = mix_batch(x, y, self.num_classes, self.cfg)
            else:
                y_t = one_hot(y, self.num_classes)

            self.optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(self.cfg.amp, self.device):
                out = self.model(x)
                if not isinstance(out, dict):
                    out = {"logits": out}
                losses = self.criterion(out, y_t)
            self.scaler.scale(losses["loss"]).backward()
            if self.cfg.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            bs = x.size(0)
            tot_loss += float(losses["loss"].detach()) * bs
            seen += bs
            correct += int((out["logits"].detach().argmax(1) == y_hard).sum())
            if step % max(1, self.cfg.log_every) == 0:
                pbar.set_postfix(loss=f"{tot_loss / max(seen, 1):.4f}",
                                 acc=f"{correct / max(seen, 1):.3f}",
                                 lr=f"{lr_now:.2e}")
        return {"loss": tot_loss / max(seen, 1), "acc": correct / max(seen, 1), "lr": lr_now}

    @torch.no_grad()
    def evaluate(self, split: str = "val") -> Dict[str, Any]:
        self.model.eval()
        logits_all, y_all, loss_sum, n = [], [], 0.0, 0
        for batch in self.loaders[split]:
            x, y = batch[0], batch[1]
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with autocast_ctx(self.cfg.amp, self.device):
                out = self.model(x)
                if not isinstance(out, dict):
                    out = {"logits": out}
            logits = out["logits"].float()
            loss_sum += float(F.cross_entropy(logits, y)) * x.size(0)
            n += x.size(0)
            logits_all.append(logits.cpu())
            y_all.append(y.cpu())
        logits_t = torch.cat(logits_all)
        y_t = torch.cat(y_all)
        pred = logits_t.argmax(1).numpy()
        yt = y_t.numpy()
        return {
            "loss": loss_sum / max(n, 1),
            "acc": accuracy_score(yt, pred),
            "balanced_acc": balanced_accuracy_score(yt, pred),
            "f1": f1_score(yt, pred, average="macro", zero_division=0),
            "logits": logits_t,
            "targets": y_t,
        }

    def fit(self) -> Dict[str, Any]:
        n, mb = count_parameters(self.model)
        self.log(f"[{self.tag}] trainable params = {n:,} ({mb:.2f} MB fp32)")
        if self.start_epoch >= self.epochs:
            self.log(f"[{self.tag}] already trained for {self.start_epoch} epochs; skipping.")
            return self.history
        bad = 0
        t0 = time.time()
        for epoch in range(self.start_epoch, self.epochs):
            tr = self.train_one_epoch(epoch)
            va = self.evaluate("val")
            self.history["train_loss"].append(tr["loss"])
            self.history["train_acc"].append(tr["acc"])
            self.history["val_loss"].append(va["loss"])
            self.history["val_acc"].append(va["acc"])
            self.history["val_balanced_acc"].append(va["balanced_acc"])
            self.history["val_f1"].append(va["f1"])
            self.history["lr"].append(tr["lr"])

            metric = va[self.cfg.monitor] if self.cfg.monitor in va else va["acc"]
            is_best = metric > self.best_metric
            if is_best:
                self.best_metric, self.best_epoch, bad = float(metric), epoch, 0
            else:
                bad += 1
            if (epoch + 1) % self.cfg.save_every == 0 or is_best:
                self.save_checkpoint(epoch, is_best)
            self.log(f"[{self.tag}] ep {epoch + 1:3d}/{self.epochs} "
                     f"| train loss {tr['loss']:.4f} acc {tr['acc']:.4f} "
                     f"| val loss {va['loss']:.4f} acc {va['acc']:.4f} "
                     f"bal {va['balanced_acc']:.4f} f1 {va['f1']:.4f} "
                     f"| lr {tr['lr']:.2e}{'  *best' if is_best else ''}")
            if bad >= self.cfg.early_stop_patience:
                self.log(f"[{self.tag}] early stop at epoch {epoch + 1} "
                         f"(no improvement for {bad} epochs)")
                break
        self.log(f"[{self.tag}] done in {(time.time() - t0) / 60:.1f} min | "
                 f"best {self.cfg.monitor}={self.best_metric:.4f} @ epoch {self.best_epoch + 1}")
        self.plot_curves()
        with open(self.cfg.report_dir / f"{self.tag}_history.json", "w") as fh:
            json.dump(self.history, fh, indent=2)
        return self.history

    def plot_curves(self) -> None:
        h = self.history
        if not h["train_loss"]:
            return
        ep = range(1, len(h["train_loss"]) + 1)
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
        ax[0].plot(ep, h["train_loss"], label="train")
        ax[0].plot(ep, h["val_loss"], label="val")
        ax[0].set_title("Loss")
        ax[0].set_xlabel("epoch")
        ax[0].legend()
        ax[0].grid(alpha=.3)
        ax[1].plot(ep, h["train_acc"], label="train acc")
        ax[1].plot(ep, h["val_acc"], label="val acc")
        ax[1].plot(ep, h["val_balanced_acc"], label="val balanced acc")
        ax[1].plot(ep, h["val_f1"], label="val macro F1")
        ax[1].set_title("Accuracy / F1")
        ax[1].set_xlabel("epoch")
        ax[1].legend()
        ax[1].grid(alpha=.3)
        ax[2].plot(ep, h["lr"])
        ax[2].set_title("Learning rate (warmup + cosine)")
        ax[2].set_xlabel("epoch")
        ax[2].grid(alpha=.3)
        fig.suptitle(f"{self.tag}: training curves")
        fig.tight_layout()
        fig.savefig(self.cfg.fig_dir / f"{self.tag}_curves.png", dpi=150)
        plt.close(fig)

    def best_model(self) -> nn.Module:
        if self.ckpt_best.exists():
            ck = torch.load(self.ckpt_best, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.log(f"[{self.tag}] loaded BEST weights (epoch {ck['epoch'] + 1})")
        self.model.eval()
        return self.model

# =============================================================================
# 7. INFERENCER  (metrics + calibration + uncertainty + explainability)
# =============================================================================
class TemperatureScaler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_t.exp().clamp(0.05, 20.0)

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, iters: int = 300) -> float:
        opt = torch.optim.LBFGS([self.log_t], lr=0.1, max_iter=iters)
        logits = logits.detach().float()
        targets = targets.detach().long()

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(self.forward(logits), targets)
            loss.backward()
            return loss

        opt.step(closure)
        return float(self.log_t.exp().clamp(0.05, 20.0))


def expected_calibration_error(probs: np.ndarray, targets: np.ndarray,
                               n_bins: int = 15) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_acc = np.zeros(n_bins)
    bin_conf = np.zeros(n_bins)
    bin_cnt = np.zeros(n_bins)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        bin_acc[i] = acc[m].mean()
        bin_conf[i] = conf[m].mean()
        bin_cnt[i] = m.sum()
        ece += m.mean() * abs(bin_acc[i] - bin_conf[i])
    return float(ece), bin_acc, bin_conf, bin_cnt


class Inferencer:
    def __init__(self, cfg: Config, model: nn.Module, loaders: Dict[str, DataLoader],
                 class_names: List[str], dm: DataModule, log: Logger,
                 device: torch.device, tag: str = "main") -> None:
        self.cfg = cfg
        self.model = model.to(device).eval()
        self.loaders = loaders
        self.class_names = class_names
        self.dm = dm
        self.log = log
        self.device = device
        self.tag = tag
        self.temperature = 1.0

    @torch.no_grad()
    def _forward_logits(self, x: torch.Tensor, tta: bool) -> torch.Tensor:
        views = [x]
        if tta:
            views += [torch.flip(x, [-1]), torch.flip(x, [-2]), torch.flip(x, [-1, -2])]
        acc = None
        for v in views:
            with autocast_ctx(self.cfg.amp, self.device):
                out = self.model(v)
            logits = (out["logits"] if isinstance(out, dict) else out).float()
            p = F.log_softmax(logits, dim=-1)
            acc = p if acc is None else acc + p
        return acc / len(views)

    @torch.no_grad()
    def predict_split(self, split: str, tta: Optional[bool] = None) -> Dict[str, Any]:
        tta = self.cfg.tta if tta is None else tta
        self.model.eval()
        L, Y, P, Fe = [], [], [], []
        for batch in tqdm(self.loaders[split], desc=f"[infer] {split}", leave=False):
            x, y = batch[0].to(self.device), batch[1]
            paths = batch[2] if len(batch) > 2 else [""] * len(y)
            logits = self._forward_logits(x, tta)
            with autocast_ctx(self.cfg.amp, self.device):
                out = self.model(x)
            if isinstance(out, dict) and "feat" in out:
                Fe.append(out["feat"].float().cpu())
            L.append(logits.cpu())
            Y.append(y)
            P.extend(list(paths))
        return {
            "logits": torch.cat(L),
            "targets": torch.cat(Y),
            "paths": P,
            "features": torch.cat(Fe) if Fe else None,
        }

    def calibrate(self) -> float:
        if not self.cfg.temperature_scaling:
            return 1.0
        val = self.predict_split("val", tta=False)
        scaler = TemperatureScaler().to("cpu")
        self.temperature = scaler.fit(val["logits"], val["targets"])
        pre = expected_calibration_error(F.softmax(val["logits"], -1).numpy(),
                                         val["targets"].numpy())[0]
        post = expected_calibration_error(
            F.softmax(val["logits"] / self.temperature, -1).numpy(), val["targets"].numpy())[0]
        self.log(f"[infer] temperature scaling T={self.temperature:.3f} | "
                 f"val ECE {pre:.4f} -> {post:.4f}")
        return self.temperature

    @torch.no_grad()
    def mc_dropout(self, split: str = "test") -> Dict[str, np.ndarray]:
        passes = self.cfg.mc_dropout_passes
        if passes <= 1:
            return {}
        self.model.eval()
        for m in self.model.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                m.train()
        probs = []
        for _ in tqdm(range(passes), desc="[infer] MC-dropout", leave=False):
            batch_probs = []
            for batch in self.loaders[split]:
                x = batch[0].to(self.device)
                with autocast_ctx(self.cfg.amp, self.device):
                    out = self.model(x)
                logits = (out["logits"] if isinstance(out, dict) else out).float()
                batch_probs.append(F.softmax(logits / self.temperature, -1).cpu())
            probs.append(torch.cat(batch_probs))
        self.model.eval()
        P = torch.stack(probs)
        mean = P.mean(0)
        ent = -(mean.clamp(min=1e-12) * mean.clamp(min=1e-12).log()).sum(-1)
        exp_ent = -(P.clamp(min=1e-12) * P.clamp(min=1e-12).log()).sum(-1).mean(0)
        mi = ent - exp_ent
        return {"mean_probs": mean.numpy(), "entropy": ent.numpy(),
                "mutual_info": mi.numpy(), "std": P.std(0).max(-1).values.numpy()}

    def full_report(self, res: Dict[str, Any], name: Optional[str] = None) -> Dict[str, Any]:
        name = name or self.tag
        logits = res["logits"]
        y = res["targets"].numpy()
        probs = F.softmax(logits / self.temperature, -1).numpy()
        pred = probs.argmax(1)
        C = len(self.class_names)
        labels = list(range(C))

        metrics: Dict[str, Any] = {
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
            "mcc": float(matthews_corrcoef(y, pred)),
            "cohen_kappa": float(cohen_kappa_score(y, pred)),
            "temperature": float(self.temperature),
        }
        y_bin = label_binarize(y, classes=labels)
        if C == 2:
            y_bin = np.hstack([1 - y_bin, y_bin])
        try:
            metrics["macro_auroc"] = float(roc_auc_score(y_bin, probs, average="macro",
                                                         multi_class="ovr"))
            metrics["macro_auprc"] = float(average_precision_score(y_bin, probs,
                                                                   average="macro"))
        except Exception:
            pass
        ece, bacc, bconf, bcnt = expected_calibration_error(probs, y)
        metrics["ece"] = ece

        rep = classification_report(y, pred, labels=labels, target_names=self.class_names,
                                    digits=4, zero_division=0)
        cm = confusion_matrix(y, pred, labels=labels)

        self.log("")
        self.log("=" * 78)
        self.log(f"TEST REPORT :: {name}")
        self.log("=" * 78)
        self.log(rep)
        self.log("Confusion matrix (rows = truth, cols = prediction):")
        self.log("          " + "".join(f"{c[:9]:>11s}" for c in self.class_names))
        for i, c in enumerate(self.class_names):
            self.log(f"{c[:9]:>9s} " + "".join(f"{v:>11d}" for v in cm[i]))
        self.log("")
        for k, v in metrics.items():
            self.log(f"  {k:<20s} = {v:.4f}")

        with open(self.cfg.report_dir / f"{name}_metrics.json", "w") as fh:
            json.dump(metrics, fh, indent=2)
        with open(self.cfg.report_dir / f"{name}_classification_report.txt", "w") as fh:
            fh.write(rep + "\n\nConfusion matrix\n" + str(cm) + "\n")

        self._plot_confusion(cm, name)
        self._plot_roc_pr(y_bin, probs, name)
        self._plot_reliability(bacc, bconf, bcnt, ece, name)
        self._dump_predictions(res, probs, pred, name)
        return {"metrics": metrics, "confusion": cm, "probs": probs, "pred": pred, "y": y}

    def _plot_confusion(self, cm: np.ndarray, name: str) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        for ax, (M, ttl, fmt) in zip(axes, [
            (cm, "Confusion matrix (counts)", "d"),
            (cm / np.clip(cm.sum(1, keepdims=True), 1, None), "Row-normalised (recall)", ".2f"),
        ]):
            im = ax.imshow(M, cmap="Blues")
            ax.set_xticks(range(len(self.class_names)))
            ax.set_yticks(range(len(self.class_names)))
            ax.set_xticklabels(self.class_names, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(self.class_names, fontsize=8)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(ttl)
            thr = M.max() / 2.0
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    ax.text(j, i, format(M[i, j], fmt), ha="center", va="center",
                            color="white" if M[i, j] > thr else "black", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(f"{name}: confusion matrices")
        fig.tight_layout()
        fig.savefig(self.cfg.fig_dir / f"{name}_confusion.png", dpi=150)
        plt.close(fig)

    def _plot_roc_pr(self, y_bin: np.ndarray, probs: np.ndarray, name: str) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        for i, c in enumerate(self.class_names):
            if y_bin[:, i].sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
            axes[0].plot(fpr, tpr, lw=1.6,
                         label=f"{c} (AUC={roc_auc_score(y_bin[:, i], probs[:, i]):.3f})")
            pr, rc, _ = precision_recall_curve(y_bin[:, i], probs[:, i])
            axes[1].plot(rc, pr, lw=1.6,
                         label=f"{c} (AP={average_precision_score(y_bin[:, i], probs[:, i]):.3f})")
        axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
        axes[0].set_xlabel("false positive rate")
        axes[0].set_ylabel("true positive rate")
        axes[0].set_title("ROC (one-vs-rest)")
        axes[0].legend(fontsize=7)
        axes[0].grid(alpha=.3)
        axes[1].set_xlabel("recall")
        axes[1].set_ylabel("precision")
        axes[1].set_title("Precision-Recall (one-vs-rest)")
        axes[1].legend(fontsize=7)
        axes[1].grid(alpha=.3)
        fig.suptitle(f"{name}: ROC & PR curves")
        fig.tight_layout()
        fig.savefig(self.cfg.fig_dir / f"{name}_roc_pr.png", dpi=150)
        plt.close(fig)

    def _plot_reliability(self, bacc, bconf, bcnt, ece, name: str) -> None:
        fig, ax = plt.subplots(figsize=(5.4, 5))
        centers = np.linspace(0, 1, len(bacc) + 1)[:-1] + 0.5 / len(bacc)
        ax.bar(centers, bacc, width=1 / len(bacc) * 0.9, edgecolor="k",
               label="accuracy", alpha=.8)
        ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
        ax.plot(centers[bcnt > 0], bconf[bcnt > 0], "ro-", ms=4, label="confidence")
        ax.set_xlabel("confidence")
        ax.set_ylabel("accuracy")
        ax.set_title(f"{name}: reliability diagram (ECE={ece:.4f})")
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(self.cfg.fig_dir / f"{name}_reliability.png", dpi=150)
        plt.close(fig)

    def _dump_predictions(self, res, probs, pred, name: str) -> None:
        rows = ["path,true,pred,correct," + ",".join(f"p_{c.replace(',', '')}"
                                                     for c in self.class_names)]
        y = res["targets"].numpy()
        paths = res["paths"] if res["paths"] else [""] * len(y)
        for i in range(len(y)):
            rows.append(
                f"\"{paths[i]}\",{self.class_names[y[i]]},{self.class_names[pred[i]]},"
                f"{int(y[i] == pred[i])}," + ",".join(f"{v:.6f}" for v in probs[i])
            )
        (self.cfg.report_dir / f"{name}_predictions.csv").write_text("\n".join(rows))

    def uncertainty_report(self, unc: Dict[str, np.ndarray], res: Dict[str, Any],
                           name: str) -> None:
        if not unc:
            return
        y = res["targets"].numpy()
        pred = unc["mean_probs"].argmax(1)
        correct = (pred == y)
        ent = unc["entropy"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        axes[0].hist(ent[correct], bins=25, alpha=.7, label="correct")
        axes[0].hist(ent[~correct], bins=25, alpha=.7, label="misclassified")
        axes[0].set_xlabel("predictive entropy")
        axes[0].set_ylabel("count")
        axes[0].set_title("MC-dropout uncertainty separates errors")
        axes[0].legend()
        axes[0].grid(alpha=.3)

        order = np.argsort(ent)
        cov, acc = [], []
        for k in range(max(1, len(order) // 20), len(order) + 1, max(1, len(order) // 20)):
            sel = order[:k]
            cov.append(k / len(order))
            acc.append(correct[sel].mean())
        axes[1].plot(cov, acc, "o-", ms=3)
        axes[1].set_xlabel("coverage (fraction auto-decided)")
        axes[1].set_ylabel("selective accuracy")
        axes[1].set_title("Risk-coverage: abstain on high entropy")
        axes[1].grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(self.cfg.fig_dir / f"{name}_uncertainty.png", dpi=150)
        plt.close(fig)
        self.log(f"[infer] mean entropy: correct={ent[correct].mean():.4f} "
                 f"wrong={ent[~correct].mean() if (~correct).sum() else float('nan'):.4f} "
                 f"| mean epistemic MI={unc['mutual_info'].mean():.4f}")

    def _denorm(self, x: torch.Tensor) -> np.ndarray:
        mean = torch.tensor(self.dm.mean).view(3, 1, 1)
        std = torch.tensor(self.dm.std).view(3, 1, 1)
        img = (x.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        return img

    def _pick_samples(self, res: Dict[str, Any]) -> List[Tuple[str, int]]:
        y = res["targets"].numpy()
        probs = F.softmax(res["logits"] / self.temperature, -1).numpy()
        pred = probs.argmax(1)
        picks: List[Tuple[str, int]] = []
        for c in range(len(self.class_names)):
            idx = np.where(y == c)[0]
            if len(idx) == 0:
                continue
            ok = idx[pred[idx] == c]
            bad = idx[pred[idx] != c]
            chosen = list(ok[np.argsort(-probs[ok, c])][: self.cfg.xai_samples_per_class])
            chosen += list(bad[: 1])
            for i in chosen:
                if res["paths"] and res["paths"][i]:
                    picks.append((res["paths"][i], int(y[i])))
        return picks

    def _load_tensor(self, path: str) -> torch.Tensor:
        tf = self.dm._eval_tf(self.cfg.img_size)
        return tf(Image.open(path).convert("RGB")).unsqueeze(0)

    def grad_cam(self, x: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        target_layer = getattr(self.model, "gradcam_layer", None)
        acts: List[torch.Tensor] = []
        grads: List[torch.Tensor] = []
        h1 = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
        try:
            h2 = target_layer.register_full_backward_hook(
                lambda m, gi, go: grads.append(go[0]))
        except Exception:
            h2 = target_layer.register_backward_hook(lambda m, gi, go: grads.append(go[0]))

        self.model.zero_grad(set_to_none=True)
        was_training = self.model.training

        # Set the entire model to train mode to permit cuDNN RNN backwards,
        # but systematically freeze BN stats and dropouts to preserve CAM
        # fidelity (and to avoid ever perturbing BN running statistics
        # during an inference-time explainability pass).
        self.model.train()
        old_dropouts = {}
        for name, m in self.model.named_modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
                m.eval()
            elif isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                old_dropouts[name] = m.p
                m.p = 0.0

        x = x.to(self.device).requires_grad_(True)
        with torch.enable_grad():
            out = self.model(x)
            logits = out["logits"] if isinstance(out, dict) else out
            ci = int(logits.argmax(1)) if class_idx is None else int(class_idx)
            logits[0, ci].backward()

        h1.remove()
        h2.remove()

        # Restore module states
        for name, m in self.model.named_modules():
            if name in old_dropouts:
                m.p = old_dropouts[name]

        if not was_training:
            self.model.eval()

        if not acts or not grads:
            return np.zeros((self.cfg.img_size, self.cfg.img_size), np.float32)
        a, g = acts[-1].detach(), grads[-1].detach()
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        return (cam - cam.min()) / (cam.ptp() + 1e-8)

    @torch.no_grad()
    def anomaly_deviation_map(self, x: torch.Tensor) -> Optional[np.ndarray]:
        """
        Visualizes AnomalyDeviationAttention's per-token gate -- how far each
        spatial location deviates from the image's own robust "healthy
        tissue" baseline (see AnomalyDeviationAttention's docstring). Each
        stage contributes a (B, N) gate map (not a pairwise attention
        matrix, since this mechanism never computes one); maps are upsampled
        to the input resolution and averaged across stages/resolutions.
        """
        if not hasattr(self.model, "set_store_attn"):
            return None
        self.model.set_store_attn(True)
        self.model.eval()
        _ = self.model(x.to(self.device))
        maps = self.model.attention_maps()
        self.model.set_store_attn(False)
        if not maps:
            return None
        layers = []
        for g in maps:
            n = g.shape[-1]
            side = int(round(math.sqrt(n)))
            if side * side != n:
                continue
            grid = g[0].reshape(1, 1, side, side).float()
            grid = F.interpolate(grid, size=x.shape[-2:], mode="bilinear", align_corners=False)
            layers.append(grid[0, 0])
        if not layers:
            return None
        m = torch.stack(layers, dim=0).mean(0).cpu().numpy()
        return (m - m.min()) / (m.ptp() + 1e-8)

    def visual_explanations(self, res: Dict[str, Any], name: str) -> None:
        picks = self._pick_samples(res)
        if not picks:
            return
        rows = []
        for path, ytrue in picks[:12]:
            x = self._load_tensor(path)
            img = self._denorm(x[0])
            cam = self.grad_cam(x) if self.cfg.run_gradcam else None
            roll = self.anomaly_deviation_map(x) if self.cfg.run_attention_rollout else None
            with torch.no_grad():
                out = self.model(x.to(self.device))
                logits = (out["logits"] if isinstance(out, dict) else out).float()
                p = F.softmax(logits / self.temperature, -1)[0].cpu().numpy()
            rows.append((img, cam, roll, ytrue, int(p.argmax()), float(p.max())))
        ncol = 3
        fig, axes = plt.subplots(len(rows), ncol, figsize=(3.2 * ncol, 3.1 * len(rows)))
        if len(rows) == 1:
            axes = np.array([axes])
        for r, (img, cam, roll, yt, yp, conf) in enumerate(rows):
            axes[r, 0].imshow(img)
            mark = "OK" if yt == yp else "XX"
            axes[r, 0].set_title(f"{mark} true={self.class_names[yt]}\n"
                                 f"pred={self.class_names[yp]} ({conf:.2f})", fontsize=7)
            axes[r, 1].imshow(img)
            if cam is not None:
                axes[r, 1].imshow(cam, cmap="jet", alpha=0.45)
            axes[r, 1].set_title("Grad-CAM", fontsize=8)
            axes[r, 2].imshow(img)
            if roll is not None:
                axes[r, 2].imshow(roll, cmap="inferno", alpha=0.45)
            axes[r, 2].set_title("Anomaly deviation map", fontsize=8)
            for c in range(ncol):
                axes[r, c].axis("off")
        fig.suptitle(f"{name}: where the model looks (Grad-CAM vs anomaly deviation map)")
        fig.tight_layout()
        fig.savefig(self.cfg.xai_dir / f"{name}_gradcam_rollout.png", dpi=140)
        plt.close(fig)
        self.log(f"[xai] saved Grad-CAM / anomaly-deviation panel for {len(rows)} samples")

    def shap_explanations(self, res: Dict[str, Any], name: str) -> None:
        if not self.cfg.run_shap:
            return
        if not HAS_SHAP:
            self.log("[xai] shap not installed -> using an occlusion-based "
                     "Shapley approximation instead (`pip install shap` for the real thing).")
            self._occlusion_attribution(res, name)
            return
        picks = self._pick_samples(res)[:4]
        if not picks:
            return
        bg_items = random.Random(self.cfg.seed).sample(
            self.dm.splits["train"], min(24, len(self.dm.splits["train"])))
        bg = torch.cat([self._load_tensor(p) for p, _ in bg_items]).to(self.device)
        X = torch.cat([self._load_tensor(p) for p, _ in picks]).to(self.device)

        class Wrap(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, z):
                o = self.m(z)
                return o["logits"] if isinstance(o, dict) else o

        try:
            expl = shap.GradientExplainer(Wrap(self.model), bg)
            sv = expl.shap_values(X, nsamples=64)
            arr = np.array(sv) if isinstance(sv, list) else sv
            fig, axes = plt.subplots(len(picks), 2, figsize=(7, 3.1 * len(picks)))
            if len(picks) == 1:
                axes = np.array([axes])
            for i, (path, yt) in enumerate(picks):
                img = self._denorm(X[i].cpu())
                s = arr[i] if arr.ndim == 5 and arr.shape[0] == len(picks) else arr[..., i]
                heat = np.abs(np.array(s)).sum(axis=tuple(range(np.array(s).ndim - 2)))
                heat = (heat - heat.min()) / (heat.ptp() + 1e-8)
                axes[i, 0].imshow(img)
                axes[i, 0].set_title(f"true={self.class_names[yt]}", fontsize=8)
                axes[i, 1].imshow(img)
                axes[i, 1].imshow(heat, cmap="hot", alpha=.5)
                axes[i, 1].set_title("SHAP |attribution|", fontsize=8)
                axes[i, 0].axis("off")
                axes[i, 1].axis("off")
            fig.suptitle(f"{name}: SHAP gradient attributions")
            fig.tight_layout()
            fig.savefig(self.cfg.xai_dir / f"{name}_shap.png", dpi=140)
            plt.close(fig)
            self.log("[xai] saved SHAP attribution panel")
        except Exception as e:
            self.log(f"[xai] SHAP failed ({e}); falling back to occlusion attribution.")
            self._occlusion_attribution(res, name)

    @torch.no_grad()
    def _occlusion_attribution(self, res: Dict[str, Any], name: str,
                               patch: int = 28, stride: int = 14) -> None:
        picks = self._pick_samples(res)[:4]
        if not picks:
            return
        fig, axes = plt.subplots(len(picks), 2, figsize=(7, 3.1 * len(picks)))
        if len(picks) == 1:
            axes = np.array([axes])
        for i, (path, yt) in enumerate(picks):
            x = self._load_tensor(path).to(self.device)
            base = F.softmax(self.model(x)["logits"].float(), -1)[0]
            ci = int(base.argmax())
            H, W = x.shape[-2:]
            heat = np.zeros((H, W), np.float32)
            cnt = np.zeros((H, W), np.float32)
            patches, coords = [], []
            for yy in range(0, H - patch + 1, stride):
                for xx in range(0, W - patch + 1, stride):
                    z = x.clone()
                    z[:, :, yy:yy + patch, xx:xx + patch] = 0.0
                    patches.append(z)
                    coords.append((yy, xx))
            for b in range(0, len(patches), 32):
                chunk = torch.cat(patches[b:b + 32])
                p = F.softmax(self.model(chunk)["logits"].float(), -1)[:, ci]
                for j, val in enumerate(p.cpu().numpy()):
                    yy, xx = coords[b + j]
                    heat[yy:yy + patch, xx:xx + patch] += float(base[ci]) - val
                    cnt[yy:yy + patch, xx:xx + patch] += 1
            heat = heat / np.clip(cnt, 1, None)
            heat = (heat - heat.min()) / (heat.ptp() + 1e-8)
            img = self._denorm(x[0].cpu())
            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f"true={self.class_names[yt]} "
                                 f"pred={self.class_names[ci]}", fontsize=8)
            axes[i, 1].imshow(img)
            axes[i, 1].imshow(heat, cmap="hot", alpha=.5)
            axes[i, 1].set_title("occlusion importance", fontsize=8)
            axes[i, 0].axis("off")
            axes[i, 1].axis("off")
        fig.suptitle(f"{name}: occlusion-based attribution (SHAP surrogate)")
        fig.tight_layout()
        fig.savefig(self.cfg.xai_dir / f"{name}_occlusion.png", dpi=140)
        plt.close(fig)
        self.log("[xai] saved occlusion attribution panel")

    def lime_explanations(self, res: Dict[str, Any], name: str) -> None:
        if not self.cfg.run_lime:
            return
        picks = self._pick_samples(res)[:4]
        if not picks:
            return
        if not HAS_LIME:
            self.log("[xai] lime/scikit-image not installed -> skipping LIME.")
            return

        def predict_fn(batch_np: np.ndarray) -> np.ndarray:
            mean = np.array(self.dm.mean, np.float32)
            std = np.array(self.dm.std, np.float32)
            z = (batch_np.astype(np.float32) / 255.0 - mean) / std
            t = torch.from_numpy(z.transpose(0, 3, 1, 2)).float()
            outs = []
            with torch.no_grad():
                for b in range(0, len(t), 32):
                    o = self.model(t[b:b + 32].to(self.device))
                    lg = (o["logits"] if isinstance(o, dict) else o).float()
                    outs.append(F.softmax(lg / self.temperature, -1).cpu().numpy())
            return np.concatenate(outs)

        explainer = lime_image.LimeImageExplainer(random_state=self.cfg.seed)
        seg = lambda im: slic(im, n_segments=120, compactness=8, sigma=1, start_label=0)
        fig, axes = plt.subplots(len(picks), 2, figsize=(7, 3.1 * len(picks)))
        if len(picks) == 1:
            axes = np.array([axes])
        for i, (path, yt) in enumerate(picks):
            pil = Image.open(path).convert("RGB").resize(
                (self.cfg.img_size, self.cfg.img_size))
            arr = np.array(pil)
            try:
                exp = explainer.explain_instance(arr, predict_fn, top_labels=1,
                                                 hide_color=0, num_samples=300,
                                                 segmentation_fn=seg)
                lab = exp.top_labels[0]
                from skimage.segmentation import mark_boundaries
                temp, mask = exp.get_image_and_mask(lab, positive_only=True,
                                                    num_features=6, hide_rest=False)
                axes[i, 0].imshow(arr)
                axes[i, 0].set_title(f"true={self.class_names[yt]}", fontsize=8)
                axes[i, 1].imshow(mark_boundaries(temp / 255.0, mask))
                axes[i, 1].set_title(f"LIME -> {self.class_names[lab]}", fontsize=8)
            except Exception as e:
                axes[i, 0].imshow(arr)
                axes[i, 1].text(.5, .5, f"LIME failed:\n{e}", ha="center", fontsize=7)
            axes[i, 0].axis("off")
            axes[i, 1].axis("off")
        fig.suptitle(f"{name}: LIME superpixel explanations")
        fig.tight_layout()
        fig.savefig(self.cfg.xai_dir / f"{name}_lime.png", dpi=140)
        plt.close(fig)
        self.log("[xai] saved LIME panel")

    def tsne_embedding(self, res: Dict[str, Any], name: str) -> None:
        if not (self.cfg.run_tsne and HAS_TSNE) or res.get("features") is None:
            return
        f = res["features"].numpy()
        y = res["targets"].numpy()
        if len(f) < 10:
            return
        per = max(5, min(30, len(f) // 4))
        emb = TSNE(n_components=2, perplexity=per, init="pca",
                   random_state=self.cfg.seed).fit_transform(f)
        fig, ax = plt.subplots(figsize=(6, 5.4))
        for c in range(len(self.class_names)):
            m = y == c
            ax.scatter(emb[m, 0], emb[m, 1], s=16, alpha=.8, label=self.class_names[c])
        ax.set_title(f"{name}: t-SNE of learned embeddings (test split)")
        ax.legend(fontsize=7)
        ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(self.cfg.fig_dir / f"{name}_tsne.png", dpi=150)
        plt.close(fig)

    def run_all(self) -> Dict[str, Any]:
        self.calibrate()
        res = self.predict_split("test")
        report = self.full_report(res, self.tag)
        unc = self.mc_dropout("test")
        self.uncertainty_report(unc, res, self.tag)
        self.tsne_embedding(res, self.tag)
        self.visual_explanations(res, self.tag)
        self.shap_explanations(res, self.tag)
        self.lime_explanations(res, self.tag)
        return report

    @torch.no_grad()
    def predict_image(self, path: str) -> Dict[str, Any]:
        x = self._load_tensor(path).to(self.device)
        logits = self._forward_logits(x, self.cfg.tta)
        probs = F.softmax(logits / self.temperature, -1)[0].cpu().numpy()
        k = int(probs.argmax())
        ent = float(-(probs * np.log(probs + 1e-12)).sum())
        return {
            "path": path,
            "label": self.class_names[k],
            "confidence": float(probs[k]),
            "entropy": ent,
            "abstain": bool(ent > math.log(len(self.class_names)) * 0.5),
            "probs": {c: float(v) for c, v in zip(self.class_names, probs)},
        }

# =============================================================================
# 8. ORCHESTRATION
# =============================================================================
def log_environment(cfg: Config, log: Logger, device: torch.device) -> None:
    log("=" * 78)
    log("MangoFormer-DF :: leakage-free, calibrated, explainable mango fruit")
    log("disease classification (from-scratch PyTorch, no pretrained weights)")
    log("=" * 78)
    log(f"time            : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"python          : {sys.version.split()[0]}")
    log(f"torch           : {torch.__version__}")
    log(f"device          : {device}")
    if device.type == "cuda":
        log(f"gpu             : {torch.cuda.get_device_name(0)}")
    log(f"seed            : {cfg.seed} (deterministic={cfg.deterministic})")
    log(f"input size      : {cfg.img_size}px")
    log("")
    log("Architectural Innovations:")
    log("   - PRIMARY: Robust-Prototype Deviation Gating -- replaces self-attention")
    log("     entirely with a mechanism purpose-built for lesion classification.")
    log("     Instead of pairwise token similarity, each stage estimates a robust")
    log("     'healthy tissue' baseline per image via Weiszfeld geometric-median")
    log("     iteration (resistant to a minority of lesion tokens skewing it, unlike")
    log("     a mean or softmax pool), then gates every token by its deviation from")
    log("     that baseline. O(N), no NxN attention matrix, no softmax over tokens.")
    log("     Fused with a parallel Local Morphological Attention branch via")
    log("     tanh-bounded cross-branch FiLM modulation.")
    log("   - Spatial-Gated Expert Router: a fully-parallel depthwise-conv mixer (no")
    log("     sequential scan, unlike the BiLSTM it replaces) preserves true 2D spatial")
    log("     adjacency, attention-pools the grid, and FiLM-modulates (tanh-bounded)")
    log("     into dual classification experts (linear + soft forest).")
    log("   - Full AMP compliance: no component manually opts out of autocast. FiLM is")
    log("     tanh-bounded so no stacked stage can blow up activations and silently")
    log("     poison BatchNorm running statistics -- the root cause of an earlier")
    log("     permanent NaN validation loss. Every remaining numerically sensitive op")
    log("     (log_softmax, log, exp, pow, normalize, norm) is one PyTorch's autocast")
    log("     policy already computes in float32 automatically, so matmuls/convs run")
    log("     at full fp16 speed while log/exp/pow domain errors stay eliminated.")
    log("")


def summarise(cfg: Config, log: Logger, results: Dict[str, Any]) -> None:
    log("")
    log("#" * 78)
    log("# FINAL SUMMARY")
    log("#" * 78)

    if "main" in results:
        m = results["main"]
        keys = ["accuracy", "balanced_accuracy", "macro_f1", "mcc", "ece"]
        log(f"{'Metric':<20s} | {'Value':>10s}")
        log("-" * 33)
        for k in keys:
            log(f"{k:<20s} | {m[k]:>10.4f}")

    log("")
    log(f"All artefacts (curves, confusion matrices, ROC/PR, reliability diagrams, "
        f"Grad-CAM / anomaly-deviation / occlusion / LIME panels, t-SNE, CSV "
        f"predictions, JSON metrics) are under: {cfg.out_dir}")
    with open(Path(cfg.report_dir) / "final_summary.json", "w") as fh:
        json.dump(results, fh, indent=2, default=str)


def main() -> Dict[str, Any]:
    cfg = Config()
    set_seed(cfg.seed, cfg.deterministic)
    device = get_device()
    log = Logger(Path(cfg.out_dir) / "run.log")
    log_environment(cfg, log, device)

    results: Dict[str, Any] = {"config": asdict(cfg)}

    # ---- data -------------------------------------------------------------
    dm = DataModule(cfg, log)
    dm.scan()
    dm.setup(img_size=cfg.img_size)
    loaders = dm.loaders()

    # ---- train the proposed model ----------------------------------------
    log("")
    log("#" * 78)
    log("# STAGE 1/2 - training MangoFormer-DF")
    log("#" * 78)
    model = MangoFormerDF(cfg, len(dm.class_names))
    trainer = Trainer(cfg, model, loaders, dm.class_names, log, device, tag="main")
    trainer.fit()
    best = trainer.best_model()

    # ---- inference immediately after training ----------------------------
    log("")
    log("#" * 78)
    log("# STAGE 2/2 - inference, calibration, uncertainty and explainability")
    log("#" * 78)
    inferencer = Inferencer(cfg, best, loaders, dm.class_names, dm, log, device, tag="main")
    report = inferencer.run_all()
    results["main"] = report["metrics"]

    # single-image deployment demo on a real test file
    demo = [p for p, _ in dm.splits["test"][:3]]
    if demo:
        log("")
        log("[deploy] single-image API demo (calibrated + abstention rule):")
        results["single_image_demo"] = []
        for p in demo:
            v = inferencer.predict_image(p)
            log(f"    {Path(p).name:<40s} -> {v['label']:<18s} "
                f"conf={v['confidence']:.3f} entropy={v['entropy']:.3f} "
                f"{'ABSTAIN (route to expert)' if v['abstain'] else 'auto-decided'}")
            results["single_image_demo"].append(v)

    summarise(cfg, log, results)

    return results


if __name__ == "__main__":
    main()
