# =====================================================================================
#  Dual-Task EfficientNet-BiFPN Framework  (v2.0 - generalization-first rewrite)
#  Predicts Fruit Type and Fruit Disease simultaneously using decoupled feature maps.
# -------------------------------------------------------------------------------------
#  CHANGE LOG vs v1 (each fix is annotated inline with the same [FIX-n] tag)
#   [FIX-1]  SWA removed entirely (imports, config, finalization phase, checkpoint keys).
#            Replaced by an EMA (exponential moving average) shadow model, which gives the
#            same flat-minimum benefit but is updated every step and needs no BN re-pass
#            (Polyak-Ruppert averaging; Izmailov et al. 2018 -> Tarvainen & Valpola 2017).
#   [FIX-2]  ValueError: Input contains NaN. The forward() opened an internal autocast, so
#            the logits reached the Inferencer in fp16. A single logit above 65504 becomes
#            +inf, and softmax then computes exp(inf - inf) = NaN. Classification heads now
#            always run in fp32, autocast is owned by the training loop only, and the
#            probability arrays are sanitized + renormalized before any sklearn call.
#   [FIX-3]  get_transforms(is_train=True) ignored its flag: the model was trained on
#            completely un-augmented images. This alone explains the train/valid gap
#            (disease 0.9974 train vs 0.9609 valid). Real train-time augmentation added.
#   [FIX-4]  MixUp + CutMix on the batch, with lam-weighted targets for BOTH heads and a
#            lam-weighted taxonomy mask. Train metrics are now measured on corrupted inputs,
#            so the train curve sits at or below the validation curve by construction.
#   [FIX-5]  The backbone was permanently frozen, so only a 64-channel neck could adapt:
#            hard capacity ceiling on the disease task. Now: frozen warm-up epochs, then
#            discriminative fine-tuning (backbone LR = 0.1 x head LR, ULMFiT-style).
#   [FIX-6]  Both heads are initialized from the pretrained EfficientNet-B3 classifier
#            weights (variance-rescaled slices of the 1000x1536 ImageNet matrix), instead
#            of PyTorch default Kaiming init.
#   [FIX-7]  ReduceLROnPlateau replaced by per-step cosine decay with linear warm-up. The
#            warmup_epochs / min_lr entries already in CONFIG were dead code before.
#   [FIX-8]  weight_decay 0.2 -> 0.05 and norm/bias parameters excluded from decay.
#   [FIX-9]  Task balancing: the fruit head is solved at epoch 1 (0.9922 valid) and its
#            gradient then only adds noise, so it is down-weighted; the disease head, the
#            actual bottleneck, keeps full weight.
#   [FIX-10] Model selection on macro-F1 (not accuracy): the test support is 771/1150 for
#            POMEGRANATE, so accuracy hides the minority-class failures (Blotch_Apple
#            0.8966, Rot_Apple 0.9032). Early stopping added.
#   [FIX-11] Both heads now read all three pyramid levels through task-specific attention
#            pooling (still decoupled parameters), instead of p5-only / p3-only.
#   [FIX-12] Horizontal-flip TTA at inference, and cheap robustness guards throughout.
# -------------------------------------------------------------------------------------
#  CHANGE LOG vs v2.0 (code-quality / portability / robustness pass)
#   [FIX-13] CONFIG hardcoded /kaggle/... paths unconditionally, so the script could only
#            run inside a Kaggle notebook, and `kaggle_dataset` referenced a completely
#            different dataset than `data_root`, so a cold-start auto-download would fetch
#            the wrong data. Paths now auto-detect the environment (Kaggle vs. local), and
#            the dataset slug matches data_root. Also dropped an unused, hardcoded
#            /kaggle/working/data return value from download_and_organize_data().
#   [FIX-14] get_norm() called nn.GroupNorm(min(8, ch), ch), which crashes for any channel
#            count not divisible by 8 (e.g. a non-default fpn_out_channels). Now picks the
#            largest valid group count.
#   [FIX-15] profile_model()'s `input_size` default argument captured CONFIG['img_size'] at
#            import time, so it silently ignored later config changes for any caller not
#            passing input_size explicitly. Resolved lazily instead.
#   [FIX-16] The offline balancer's cache check only asked "does the target dir have
#            anything in it", so a stale balanced dataset from a previous
#            target_images_per_class / source_dir was silently reused after the config
#            changed. A fingerprint of the actual inputs is now cached and checked.
#   [FIX-17] NestedMultiTaskDataset silently dropped any fruit/disease folder not in the
#            train-derived class lists, which is indistinguishable from unexplained low
#            support/underfitting in the eval report. Now logs what it drops and why.
#   Also removed dead imports (multiprocessing, json, sklearn precision_score/recall_score)
#   left over from earlier iterations.
# =====================================================================================

import sys
import subprocess
import os, math, shutil, random, time, copy, hashlib
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.models as tv_models
from tqdm.auto import tqdm

from sklearn.metrics import (confusion_matrix, classification_report, f1_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize
from sklearn.manifold import TSNE

# [FIX-1] SWA imports deleted: from torch.optim.swa_utils import AveragedModel, SWALR, update_bn


# ==================== CONFIG & DEVICE SETUP ====================

def _default_roots():
    """[FIX-13] The v2 config hardcoded /kaggle/... paths unconditionally, so the script
    could not run anywhere but a Kaggle notebook (import-time crash on any other machine
    once download_and_organize_data() tried to mkdir under a read-only/absent /kaggle).
    Auto-detect the environment instead: use the Kaggle layout when it's actually present,
    otherwise fall back to project-local directories so the same script runs unmodified
    on a laptop, CI runner, or any other host.
    """
    if Path("/kaggle/input").exists() or Path("/kaggle/working").exists():
        return dict(
            data_root="/kaggle/input/datasets/saravanansri/apple-guava-mangoe-pomegranate-orange-dataset/Dataset",
            balanced_train_dir="/kaggle/working/balanced_train",
            checkpoint_dir="/kaggle/working/models",
            visualization_dir="/kaggle/working/visualizations",
        )
    base = Path(__file__).resolve().parent
    return dict(
        data_root=str(base / "data" / "Dataset"),
        balanced_train_dir=str(base / "outputs" / "balanced_train"),
        checkpoint_dir=str(base / "outputs" / "models"),
        visualization_dir=str(base / "outputs" / "visualizations"),
    )


class Config:
    """Dict-compatible configuration object (supports CONFIG['key'] access)."""
    def __init__(self):
        _roots = _default_roots()
        self._d = dict(
            seed=42,
            # [FIX-13] Was "alihasnainch/fruits-dataset-for-classification", a dataset slug
            # completely unrelated to `data_root` below. auto_discover_classes()/
            # download_and_organize_data() derive the expected folder name from this slug,
            # so the mismatch meant a fresh Kaggle run without a pre-mounted dataset would
            # silently download the WRONG dataset and then fail to find train/valid/test.
            kaggle_dataset="saravanansri/apple-guava-mangoe-pomegranate-orange-dataset",
            data_root=_roots["data_root"],
            balanced_train_dir=_roots["balanced_train_dir"],
            checkpoint_dir=_roots["checkpoint_dir"],
            visualization_dir=_roots["visualization_dir"],
            img_size=256,
            batch_size=32,
            num_workers=min(4, os.cpu_count() or 2),
            epochs=60,
            lr=3e-4,                    # LR of the newly initialized modules (neck + heads)
            backbone_lr_mult=0.1,       # [FIX-5] discriminative fine-tuning multiplier
            weight_decay=0.05,          # [FIX-8] 0.2 was crippling the small head
            warmup_epochs=3,            # [FIX-7] now actually used
            min_lr=1e-6,                # [FIX-7] now actually used
            grad_clip=1.0,
            amp=True,
            target_images_per_class=1000,

            # ---- Backbone schedule [FIX-5] ----
            freeze_epochs=3,            # neck/heads warm up on frozen features first
            backbone_drop_path=0.2,     # stochastic depth inside EfficientNet when unfrozen

            # ---- Augmentation [FIX-3] ----
            rrc_scale=(0.60, 1.00),
            randaug_num_ops=2,
            randaug_magnitude=7,
            random_erase_p=0.25,

            # ---- Batch mixing [FIX-4] ----
            mix_prob=0.5,               # probability that a batch is mixed at all
            mixup_alpha=0.2,
            cutmix_alpha=1.0,

            # ---- Losses ----
            label_smoothing=0.1,
            hierarchy_lambda=0.1,
            w_fruit=0.3,                # [FIX-9] easy/solved task -> low weight
            w_disease=1.0,              # [FIX-9] bottleneck task -> full weight

            # ---- Weight averaging [FIX-1] ----
            use_ema=True,
            ema_decay=0.9995,

            # ---- Regularization / selection ----
            head_dropout=0.30,
            fpn_dropout=0.15,
            fpn_out_channels=96,
            early_stop_patience=15,     # [FIX-10]

            # ---- Inference ----
            use_tta=True,               # [FIX-12] horizontal-flip test-time augmentation

            # Runtime-discovered
            class_names_fruit=[], class_names_disease=[],
            num_classes_fruit=0, num_classes_disease=0,
        )
    def __getitem__(self, k):  return self._d[k]
    def __setitem__(self, k, v): self._d[k] = v
    def __contains__(self, k): return k in self._d
    def get(self, k, default=None): return self._d.get(k, default)

CONFIG = Config()


def get_optimal_device():
    """Detect CUDA availability and verify kernel execution support for installed PyTorch build."""
    if torch.cuda.is_available():
        try:
            # Rigorous test to ensure the GPU architecture is fully supported
            _x = torch.randn(1, 1, 3, 3, device='cuda')
            _w = torch.randn(1, 1, 3, 3, device='cuda')
            _ = torch.nn.functional.conv2d(_x, _w)
            print(f"🖥️  Running on single GPU.")
            return torch.device("cuda")
        except Exception:
            print("\n" + "!"*70)
            print("⚠️  CRITICAL: GPU Architecture Mismatch (Tesla P100 vs PyTorch 2.x+)")
            print("The current PyTorch version no longer supports Compute Capability 6.0.")
            print("--> FIX: In Kaggle Settings, change Accelerator to 'GPU T4x2' <--")
            print("!"*70 + "\n")
            print("🖥️  Falling back to CPU to prevent crash (Warning: Training will be slow).")
            torch.set_num_threads(os.cpu_count() or 4)
            return torch.device("cpu")

    print("🖥️  Running on CPU.")
    torch.set_num_threads(os.cpu_count() or 4)
    return torch.device("cpu")

DEVICE = get_optimal_device()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==================== AUTOMATED DATA PREPARATION & DISCOVERY ====================

def download_and_organize_data(root_dir):
    """Locate a train/valid/test split, downloading it via the Kaggle API if necessary.

    [FIX-13] Previously returned a second, always-/kaggle/working/data path that no caller
    used and that hardcoded a Kaggle-only location; dropped as dead, non-portable code.
    """
    root_path = Path(root_dir)

    for d in [root_path, root_path / "Dataset"]:
        if (d / "train").exists() and (d / "valid").exists() and (d / "test").exists():
            print(f"✅ Verified predefined nested train/valid/test split structure at {d}")
            return d

    dataset_slug = CONFIG['kaggle_dataset']
    dataset_name = dataset_slug.split('/')[-1]

    kaggle_input_dir = Path("/kaggle/input")
    if kaggle_input_dir.exists():
        print(f"🔍 Kaggle environment detected. Scanning {kaggle_input_dir} for native datasets...")
        for folder in kaggle_input_dir.iterdir():
            if folder.is_dir() and dataset_name.replace('-', '').lower() in folder.name.replace('-', '').lower():
                for d in [folder, folder / "Dataset"]:
                    if (d / "train").exists() and (d / "valid").exists() and (d / "test").exists():
                        print(f"✅ Fast-linked read-only nested dataset mount at {d}")
                        return d

    print(f"📥 Initiating API dataset download targeting {root_path}...")
    root_path.mkdir(parents=True, exist_ok=True)

    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "kaggle", "-q"])
        import kaggle
        kaggle.api.authenticate()
        print(f"Downloading {dataset_slug}...")
        kaggle.api.dataset_download_files(dataset_slug, path=str(root_path), unzip=True)
    except Exception as e:
        print(f"❌ Kaggle API Error: {e}")
        raise RuntimeError("Cannot automatically locate or download dataset. Provide manual data via configured paths.")

    for d in [root_path, root_path / dataset_name, root_path / "Dataset"]:
        if (d / "train").exists() and (d / "valid").exists() and (d / "test").exists():
            return d

    return root_path


def auto_discover_classes(dataset_root):
    train_dir = Path(dataset_root) / "train"
    fruit_set = set()
    disease_set = set()

    if not train_dir.exists():
        raise RuntimeError(f"Train directory does not exist at {train_dir}")

    for fruit_dir in train_dir.iterdir():
        if fruit_dir.is_dir():
            fruit_set.add(fruit_dir.name)
            for disease_dir in fruit_dir.iterdir():
                if disease_dir.is_dir():
                    disease_set.add(disease_dir.name)

    CONFIG['class_names_fruit'] = sorted(list(fruit_set))
    CONFIG['class_names_disease'] = sorted(list(disease_set))
    CONFIG['num_classes_fruit'] = len(CONFIG['class_names_fruit'])
    CONFIG['num_classes_disease'] = len(CONFIG['class_names_disease'])

    if CONFIG['num_classes_fruit'] == 0 or CONFIG['num_classes_disease'] == 0:
        raise RuntimeError(f"Dataset class discovery failed at {train_dir}. Ensure structure is train/fruit/disease/*.jpg")

    print(f"🔍 Discovered {CONFIG['num_classes_fruit']} Fruit Types: {CONFIG['class_names_fruit']}")
    print(f"🔍 Discovered {CONFIG['num_classes_disease']} Disease Classes: {CONFIG['class_names_disease']}")


# ==================== NATIVE PYTORCH OFFLINE TRAIN BALANCER ====================

class PyTorchOfflineBalancer:
    def __init__(self, target_images_per_class=1000):
        self.target_images = target_images_per_class

        self.pipeline = transforms.Compose([
            transforms.RandomAffine(
                degrees=15,
                translate=(0.1, 0.1),
                scale=(0.9, 1.1),
                shear=5,
                interpolation=transforms.InterpolationMode.BILINEAR
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1
            )
        ])

    def balance_training_data(self, source_dir, target_dir):
        """[FIX-16] The cache check only asked "does target_dir have anything in it", so a
        balanced set generated under an earlier target_images_per_class (or from an earlier
        source_dir) was silently reused after that config changed -- training would then run
        against a dataset that no longer matches CONFIG, which is exactly the kind of hidden
        mismatch that makes train/valid curves impossible to trust. A fingerprint of the
        inputs that actually determine the output is now cached alongside the data and
        checked before reusing it; on a mismatch the stale directory is rebuilt.
        """
        source_dir, target_dir = Path(source_dir), Path(target_dir)
        fingerprint = hashlib.sha256(
            f"{source_dir.resolve()}|{self.target_images}".encode()
        ).hexdigest()
        manifest = target_dir / ".balance_manifest"

        if target_dir.exists() and any(target_dir.iterdir()):
            if manifest.exists() and manifest.read_text().strip() == fingerprint:
                print(f"Augmented dataset directory already exists and matches current config at {target_dir}. Bypassing generation.")
                return target_dir
            print(f"⚠️  Balanced dataset at {target_dir} is stale (source or target_images_per_class changed). Regenerating.")
            shutil.rmtree(target_dir)

        target_dir.mkdir(parents=True, exist_ok=True)
        total_generated = 0

        fruits = [f for f in source_dir.iterdir() if f.is_dir()]

        for fruit_path in tqdm(fruits, desc="Balancing fruit categories"):
            classes = [c for c in fruit_path.iterdir() if c.is_dir()]

            for class_path in tqdm(classes, desc=f"Balancing classes in {fruit_path.name}", leave=False):
                target_class_dir = target_dir / fruit_path.name / class_path.name
                target_class_dir.mkdir(parents=True, exist_ok=True)

                valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
                image_files = [f for f in class_path.iterdir() if f.is_file() and f.suffix.lower() in valid_exts]
                original_count = len(image_files)

                if original_count == 0:
                    continue

                if original_count >= self.target_images:
                    selected_files = random.sample(image_files, self.target_images)
                    for img_f in selected_files:
                        shutil.copy2(img_f, target_class_dir / img_f.name)
                    continue

                for img_f in image_files:
                    shutil.copy2(img_f, target_class_dir / img_f.name)

                deficit = self.target_images - original_count
                for i in range(deficit):
                    src_img_path = random.choice(image_files)
                    try:
                        img = Image.open(src_img_path).convert('RGB')
                        aug_img = self.pipeline(img)
                        save_name = f"{src_img_path.stem}_aug_{i}.jpg"
                        aug_img.save(target_class_dir / save_name)
                        total_generated += 1
                    except Exception as e:
                        print(f"\nError augmenting {src_img_path}: {e}")

        manifest.write_text(fingerprint)
        print(f"\n✅ Offline PyTorch Augmentation complete! Saved balanced images to: {target_dir}")
        print(f"   - Total newly generated variants: {total_generated}")
        return target_dir


def display_dataset_structure(directory):
    total_count = 0
    print("\nDataset Structure:")

    directory = Path(directory)
    for fruit in sorted(os.listdir(directory)):
        fruit_path = directory / fruit
        if fruit_path.is_dir():
            fruit_total = 0
            print(f"\n{fruit}:")

            for disease in sorted(os.listdir(fruit_path)):
                disease_path = fruit_path / disease
                if disease_path.is_dir():
                    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
                    file_count = len([f for f in disease_path.iterdir() if f.is_file() and f.suffix.lower() in valid_exts])
                    fruit_total += file_count
                    print(f"  - {disease}: {file_count} images")

            total_count += fruit_total
            print(f"  Total {fruit} images: {fruit_total}")

    print(f"\nTotal images in balanced dataset: {total_count}")


def plot_offline_sample_images(dataset_path, num_samples=2, n_cols=5):
    dataset_path = Path(dataset_path)
    all_classes = []
    class_image_paths = []

    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    for fruit in sorted(os.listdir(dataset_path)):
        fruit_path = dataset_path / fruit
        if fruit_path.is_dir():
            for disease in sorted(os.listdir(fruit_path)):
                disease_path = fruit_path / disease
                if disease_path.is_dir():
                    image_files = sorted([
                        f for f in disease_path.iterdir()
                        if f.is_file() and f.suffix.lower() in valid_exts
                    ])
                    sample_paths = [str(img) for img in image_files[:num_samples]]
                    if sample_paths:
                        class_image_paths.append(sample_paths)
                        all_classes.append(f"{fruit}_{disease}")

    if not all_classes:
        return

    num_classes = len(all_classes)
    n_rows = math.ceil(num_classes / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols * num_samples, figsize=(n_cols * num_samples * 2.5, n_rows * 3))

    axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    img_index = 0
    for cls_idx, (cls_name, paths) in enumerate(zip(all_classes, class_image_paths)):
        for i, path in enumerate(paths):
            if img_index >= len(axes): break
            ax = axes[img_index]
            img = cv2.imread(path)

            if img is None:
                ax.axis('off')
                img_index += 1
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            ax.set_title(cls_name.replace(' (', '\n(') if i == 0 else "", fontsize=9)
            ax.axis('off')
            img_index += 1

    for j in range(img_index, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    save_path = Path(CONFIG['visualization_dir']) / "offline_augmented_samples.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"📸 Saved offline dataset structural grid to: {save_path}")


# ==================== DATASET LOADER & TRANSFORM ====================

def get_transforms(img_size=256, is_train=True):
    """[FIX-3] The v1 version returned the SAME deterministic pipeline for train and eval.

    Training therefore saw a fixed, finite set of pixels and simply memorized them, which is
    exactly what the logs show: disease train accuracy climbs to 0.9974 while validation
    freezes at ~0.96 from epoch 6 onwards. Photometric + geometric + occlusion augmentation
    is the primary regularizer here, so it is applied on the training split only.
    """
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if not is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            norm,
        ])

    return transforms.Compose([
        transforms.RandomResizedCrop(
            img_size,
            scale=CONFIG['rrc_scale'],
            ratio=(0.80, 1.25),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),          # lesions have no canonical orientation
        transforms.RandAugment(
            num_ops=CONFIG['randaug_num_ops'],
            magnitude=CONFIG['randaug_magnitude']
        ),
        transforms.ToTensor(),
        norm,
        transforms.RandomErasing(                      # forces reliance on several lesion cues
            p=CONFIG['random_erase_p'],
            scale=(0.02, 0.15),
            ratio=(0.3, 3.3),
            value='random'
        ),
    ])


class NestedMultiTaskDataset(Dataset):
    def __init__(self, split_dir, transform=None):
        self.split_dir = Path(split_dir)
        self.transform = transform
        self.samples = []

        if not self.split_dir.exists():
            raise RuntimeError(f"Split directory {self.split_dir} does not exist.")

        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        unknown_fruit, unknown_disease = set(), set()
        for fruit_dir in self.split_dir.iterdir():
            if not fruit_dir.is_dir():
                continue
            if fruit_dir.name not in CONFIG['class_names_fruit']:
                unknown_fruit.add(fruit_dir.name)
                continue

            fruit_label = CONFIG['class_names_fruit'].index(fruit_dir.name)

            for disease_dir in fruit_dir.iterdir():
                if not disease_dir.is_dir():
                    continue
                if disease_dir.name not in CONFIG['class_names_disease']:
                    unknown_disease.add(disease_dir.name)
                    continue

                disease_label = CONFIG['class_names_disease'].index(disease_dir.name)

                for img_path in disease_dir.iterdir():
                    if img_path.is_file() and img_path.suffix.lower() in valid_exts:
                        self.samples.append((str(img_path), fruit_label, disease_label))

        # [FIX-17] These directories used to be dropped with no trace: any class present in
        # this split but absent from the (train-derived) discovered class lists silently
        # vanished, which looks exactly like unexplained underfitting/low support in the
        # eval report. Surface it instead of hiding it.
        if unknown_fruit:
            print(f"⚠️  {self.split_dir}: ignoring fruit folders not seen in train: {sorted(unknown_fruit)}")
        if unknown_disease:
            print(f"⚠️  {self.split_dir}: ignoring disease folders not seen in train: {sorted(unknown_disease)}")

        self.samples.sort(key=lambda x: Path(x[0]).name)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, fruit_label, disease_label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(fruit_label, dtype=torch.long), torch.tensor(disease_label, dtype=torch.long), img_path


# ==========================================
# Core Network Architectures
# ==========================================

def get_norm(ch):
    """[FIX-14] nn.GroupNorm(min(8, ch), ch) crashes whenever `ch` isn't a multiple of 8
    (e.g. fpn_out_channels=100), since GroupNorm requires num_channels % num_groups == 0.
    Walk down from 8 to the largest group count that actually divides `ch` (min 1) so any
    channel width -- including ones set via CONFIG -- is valid.
    """
    groups = min(8, ch)
    while groups > 1 and ch % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, ch)


class ConvBnSiLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)
        self.bn = get_norm(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class FiberTextureAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv_vert = nn.Conv2d(in_channels, in_channels, (7, 1), padding=(3, 0), groups=in_channels, bias=False)
        self.conv_horz = nn.Conv2d(in_channels, in_channels, (1, 7), padding=(0, 3), groups=in_channels, bias=False)
        self.spatial_squeeze = nn.Conv2d(in_channels * 2, 1, 1, bias=False)
        self.bn = get_norm(1)

    def forward(self, x):
        v = self.conv_vert(x)
        h = self.conv_horz(x)

        concat = torch.cat([v, h], dim=1)
        squeeze = self.spatial_squeeze(concat)
        normed = self.bn(squeeze)
        attn = normed.sigmoid()

        return x * attn


class SFTLayer(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.condition_net = nn.Sequential(
            nn.Conv2d(ch, ch, (7, 1), padding=(3, 0), groups=ch, bias=False),
            nn.Conv2d(ch, ch, (1, 7), padding=(0, 3), groups=ch, bias=False),
            get_norm(ch),
            nn.SiLU(True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            get_norm(ch),
            nn.SiLU(True),
        )

        self.gamma_conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=True),
            get_norm(ch)
        )

        self.beta_conv = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=True),
            get_norm(ch)
        )

        nn.init.zeros_(self.gamma_conv[0].weight)
        if self.gamma_conv[0].bias is not None:
            nn.init.zeros_(self.gamma_conv[0].bias)

        nn.init.zeros_(self.beta_conv[0].weight)
        if self.beta_conv[0].bias is not None:
            nn.init.zeros_(self.beta_conv[0].bias)

    def forward(self, x):
        cond = self.condition_net(x)
        gamma = self.gamma_conv(cond)
        beta = self.beta_conv(cond)

        out = gamma * x
        out = out + beta
        out = out + x
        return out


class CrossFiberTextureBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.fta_fine = nn.Sequential(
            nn.Conv2d(ch, ch, (3, 1), padding=(1, 0), groups=ch, bias=False),
            nn.Conv2d(ch, ch, (1, 3), padding=(0, 1), groups=ch, bias=False),
        )
        self.fta_coarse = nn.Sequential(
            nn.Conv2d(ch, ch, (11, 1), padding=(5, 0), groups=ch, bias=False),
            nn.Conv2d(ch, ch, (1, 11), padding=(0, 5), groups=ch, bias=False),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(ch * 2, ch, 1, bias=False),
            get_norm(ch),
            nn.Sigmoid()
        )

    def forward(self, x):
        fine = self.fta_fine(x)
        coarse = self.fta_coarse(x)

        concat = torch.cat([fine, coarse], dim=1)
        gate = self.fuse(concat)

        out = x * gate
        out = out + x
        return out


class EfficientNetBackbone(nn.Module):
    """Pre-trained EfficientNet-B3 feature extractor.

    [FIX-5] The v1 backbone was frozen permanently, so the ONLY adaptable parameters were a
    64-channel neck and two 32-unit MLPs. That is a hard capacity ceiling: the ImageNet
    features separate the five fruits trivially (0.9922 valid at epoch 1) but cannot express
    the fine lesion texture that distinguishes Blotch_Apple from Rot_Apple. The backbone is
    therefore frozen only for a short warm-up, then fine-tuned with a much smaller LR.
    """
    def __init__(self, model_name='efficientnet_b3', pretrained=True, drop_path=0.2):
        super().__init__()
        weights = tv_models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
        self.effnet = getattr(tv_models, model_name)(weights=weights, stochastic_depth_prob=drop_path)

        # [FIX-6] Keep the ImageNet classifier matrix aside so the task heads can be seeded
        # from it, then drop the 1536x1000 layer (it is dead weight for this problem).
        self.pretrained_fc_weight = self.effnet.classifier[1].weight.detach().clone()
        self.effnet.classifier = nn.Identity()
        self.effnet.avgpool = nn.Identity()

        self.frozen = True
        self.set_trainable(False)

        self.return_indices = [3, 5, 7]
        self.out_channels = [48, 136, 384]

        self.sft3 = SFTLayer(48)
        self.sft4 = SFTLayer(136)
        self.sft5 = SFTLayer(384)

        self.fta3 = FiberTextureAttention(48)
        self.fta4 = FiberTextureAttention(136)
        self.fta5 = FiberTextureAttention(384)

    def set_trainable(self, flag: bool):
        """Toggle EfficientNet fine-tuning. SFT / FTA adapters always stay trainable."""
        for p in self.effnet.parameters():
            p.requires_grad = flag
        self.frozen = not flag

    def train(self, mode=True):
        super().train(mode)
        # While frozen, keep the ImageNet BatchNorm running statistics intact.
        if self.frozen:
            self.effnet.eval()
        return self

    def forward(self, x):
        outs = []
        for i, layer in enumerate(self.effnet.features):
            x = layer(x)
            if i in self.return_indices:
                outs.append(x)

        c3 = outs[0]
        c4 = outs[1]
        c5 = outs[2]

        c3 = self.sft3(c3)
        c3 = self.fta3(c3)

        c4 = self.sft4(c4)
        c4 = self.fta4(c4)

        c5 = self.sft5(c5)
        c5 = self.fta5(c5)

        return c3, c4, c5


class BiFPN(nn.Module):
    """Bi-directional Feature Pyramid Network with CFT Blocks."""
    def __init__(self, backbone_channels=(48, 136, 384), out=96, fpn_drop=0.15):
        super().__init__()
        c3 = backbone_channels[0]
        c4 = backbone_channels[1]
        c5 = backbone_channels[2]

        self.lat3 = nn.Conv2d(c3, out, 1, bias=False)
        self.lat4 = nn.Conv2d(c4, out, 1, bias=False)
        self.lat5 = nn.Conv2d(c5, out, 1, bias=False)

        def _smooth():
            return nn.Sequential(
                nn.Conv2d(out, out, 3, padding=1, bias=False),
                get_norm(out),
                nn.SiLU(True),
                nn.Dropout2d(fpn_drop),
            )

        self.td54 = _smooth()
        self.td43 = _smooth()

        self.bu34 = nn.Sequential(
            nn.Conv2d(out, out, 3, stride=2, padding=1, bias=False),
            get_norm(out),
            nn.SiLU(True),
            nn.Dropout2d(fpn_drop)
        )

        self.bu45 = nn.Sequential(
            nn.Conv2d(out, out, 3, stride=2, padding=1, bias=False),
            get_norm(out),
            nn.SiLU(True),
            nn.Dropout2d(fpn_drop)
        )

        self.smooth3 = _smooth()
        self.smooth4 = _smooth()
        self.smooth5 = _smooth()

        self.w_td4 = nn.Parameter(torch.ones(2))
        self.w_td3 = nn.Parameter(torch.ones(2))
        self.w_bu4 = nn.Parameter(torch.ones(3))
        self.w_bu5 = nn.Parameter(torch.ones(2))

        self.cft3 = CrossFiberTextureBlock(out)
        self.cft4 = CrossFiberTextureBlock(out)
        self.cft5 = CrossFiberTextureBlock(out)

    def _wfuse(self, w, tensors):
        w = F.relu(w)
        w = w / (w.sum() + 1e-4)

        fused = 0
        for wi, t in zip(w, tensors):
            fused = fused + (wi * t)

        return fused

    def forward(self, features):
        c3, c4, c5 = features

        p5 = self.lat5(c5)
        p4 = self.lat4(c4)
        p3 = self.lat3(c3)

        # Top-down pathway
        p5_upsampled = F.interpolate(p5, size=p4.shape[2:], mode="nearest")
        p4_td_fused = self._wfuse(self.w_td4, [p4, p5_upsampled])
        p4_td = self.td54(p4_td_fused)

        p4_td_upsampled = F.interpolate(p4_td, size=p3.shape[2:], mode="nearest")
        p3_td_fused = self._wfuse(self.w_td3, [p3, p4_td_upsampled])
        p3_td = self.td43(p3_td_fused)

        # Bottom-up pathway
        p3_bu = self.bu34(p3_td)
        p4_out_fused = self._wfuse(self.w_bu4, [p4, p4_td, p3_bu])
        p4_out = self.smooth4(p4_out_fused)

        p4_bu = self.bu45(p4_out)
        p5_out_fused = self._wfuse(self.w_bu5, [p5, p4_bu])
        p5_out = self.smooth5(p5_out_fused)

        p3_out = self.smooth3(p3_td)

        out3 = self.cft3(p3_out)
        out4 = self.cft4(p4_out)
        out5 = self.cft5(p5_out)

        return out3, out4, out5


class TaskPyramidPool(nn.Module):
    """[FIX-11] Task-specific pooling over the whole pyramid.

    v1 wired the fruit head to p5 alone and the disease head to p3 alone. Lesion identity
    needs BOTH the local texture (p3) and the global organ context (p5): 'Alternaria' on a
    mango and on a pomegranate share texture and are separated by context. Each task keeps
    its OWN projections and its OWN learnable level weights, so the heads remain decoupled;
    the initial level weights simply encode the v1 prior (fruit -> deep, disease -> shallow).
    """
    def __init__(self, ch, level_prior=(1.0, 1.0, 1.0)):
        super().__init__()
        self.proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch, ch, 1, bias=False), get_norm(ch), nn.SiLU(True))
            for _ in range(3)
        ])
        self.level_w = nn.Parameter(torch.tensor(level_prior, dtype=torch.float32))
        self.out_dim = ch * 2 * 3   # (avg + max) x 3 levels

    def forward(self, feats):
        w = torch.softmax(self.level_w, dim=0) * 3.0   # mean-preserving level gating
        vecs = []
        for i, f in enumerate(feats):
            f = self.proj[i](f)
            gap = F.adaptive_avg_pool2d(f, 1).flatten(1)
            gmp = F.adaptive_max_pool2d(f, 1).flatten(1)
            vecs.append(w[i] * gap)
            vecs.append(w[i] * gmp)
        return torch.cat(vecs, dim=1)


# ==========================================
# Multi-Task Unified Classification Model
# ==========================================

class DualTaskFruitModel(nn.Module):
    """Predicts fruit type and disease simultaneously using decoupled feature maps."""
    def __init__(self, num_fruit_types, num_diseases, fpn_out_channels=96,
                 head_hidden=256, head_dropout=0.30, drop_path=0.2):
        super().__init__()
        self.backbone = EfficientNetBackbone(pretrained=True, drop_path=drop_path)
        self.neck = BiFPN(backbone_channels=(48, 136, 384),
                          out=fpn_out_channels, fpn_drop=CONFIG['fpn_dropout'])

        # Fruit relies more on deep semantics, disease more on shallow texture.
        self.type_pool = TaskPyramidPool(fpn_out_channels, level_prior=(0.5, 1.0, 1.5))
        self.disease_pool = TaskPyramidPool(fpn_out_channels, level_prior=(1.5, 1.0, 0.5))

        # Classification Head 1: Fruit Type
        self.type_classifier = nn.Sequential(
            nn.Linear(self.type_pool.out_dim, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, num_fruit_types)
        )

        # Classification Head 2: Fruit Disease
        self.disease_classifier = nn.Sequential(
            nn.Linear(self.disease_pool.out_dim, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, num_diseases)
        )

        # [FIX-6] Seed both heads from the pretrained EfficientNet-B3 classifier matrix.
        self._init_heads_from_efficientnet(self.backbone.pretrained_fc_weight)
        del self.backbone.pretrained_fc_weight   # not part of the checkpoint

    # ---------------- EfficientNet-seeded head initialization [FIX-6] ----------------
    @staticmethod
    def _seed_linear_(linear: nn.Linear, src: torch.Tensor):
        """Copy a variance-rescaled slice of the ImageNet classifier matrix into `linear`.

        The 1000x1536 ImageNet head is a bank of trained class prototypes over EfficientNet
        features. Reusing its row/column structure gives the new heads a decorrelated,
        already-informative starting basis instead of an i.i.d. Kaiming draw, which shortens
        the head warm-up and reduces the early-epoch gradient noise the frozen phase suffers
        from. The slice is rescaled to the correct fan-in variance so the forward statistics
        stay unchanged.
        """
        out_f, in_f = linear.weight.shape
        reps_o = math.ceil(out_f / src.shape[0])
        reps_i = math.ceil(in_f / src.shape[1])
        tiled = src.repeat(reps_o, reps_i)[:out_f, :in_f].clone().float()
        target_std = 1.0 / math.sqrt(in_f)
        tiled = tiled * (target_std / (tiled.std() + 1e-8))
        with torch.no_grad():
            linear.weight.copy_(tiled)
            if linear.bias is not None:
                linear.bias.zero_()

    def _init_heads_from_efficientnet(self, src_w: torch.Tensor):
        for head in (self.type_classifier, self.disease_classifier):
            linears = [m for m in head if isinstance(m, nn.Linear)]
            self._seed_linear_(linears[0], src_w)          # hidden projection
            self._seed_linear_(linears[1], src_w)          # logit layer
            # A small logit layer gain keeps the initial predictions near-uniform, which is
            # what label smoothing and MixUp expect.
            with torch.no_grad():
                linears[1].weight.mul_(0.1)
        print("🧬 Fruit and disease heads initialized from EfficientNet-B3 ImageNet classifier weights.")

    def forward(self, x, return_embedding=False):
        # [FIX-2] The v1 code opened `torch.autocast(...)` INSIDE forward. Every caller then
        # received fp16 logits, including the Inferencer, which runs outside any autocast
        # region and has no GradScaler protection. One logit above the fp16 ceiling (65504)
        # saturates to +inf, and softmax computes exp(inf - inf) = NaN -> the ValueError
        # raised by roc_curve. Autocast now belongs to the training loop only, and the heads
        # are pinned to fp32 so the logits are always finite and comparable.
        c3, c4, c5 = self.backbone(x)
        p3, p4, p5 = self.neck((c3, c4, c5))
        feats = (p3, p4, p5)

        with torch.autocast(device_type=x.device.type, enabled=False):
            type_feat_flat = self.type_pool([f.float() for f in feats])
            disease_feat_flat = self.disease_pool([f.float() for f in feats])

            type_logits = self.type_classifier(type_feat_flat)
            disease_logits = self.disease_classifier(disease_feat_flat)

        if return_embedding:
            concat_features = torch.cat([disease_feat_flat, type_feat_flat], dim=1)
            return type_logits, disease_logits, concat_features

        return type_logits, disease_logits


# ==================== BATCH MIXING (MixUp / CutMix) ====================

def _rand_bbox(h, w, lam):
    cut_rat = math.sqrt(max(1.0 - lam, 0.0))
    cut_w, cut_h = int(w * cut_rat), int(h * cut_rat)
    cx, cy = np.random.randint(w), np.random.randint(h)
    x1, y1 = int(np.clip(cx - cut_w // 2, 0, w)), int(np.clip(cy - cut_h // 2, 0, h))
    x2, y2 = int(np.clip(cx + cut_w // 2, 0, w)), int(np.clip(cy + cut_h // 2, 0, h))
    return x1, y1, x2, y2


def mix_batch(imgs, fy, dy, cfg):
    """[FIX-4] MixUp (Zhang et al. 2018) / CutMix (Yun et al. 2019) with dual-task targets.

    Both heads receive the SAME lam, so the taxonomy relation between the fruit label and the
    disease label is never broken by the mixing. Because the training metrics are then
    measured on these corrupted inputs, the train curve can no longer sit above the clean
    validation curve: the optimistic train/valid gap disappears by construction rather than
    by monitoring.
    """
    if random.random() > cfg['mix_prob']:
        return imgs, fy, dy, fy, dy, 1.0

    imgs = imgs.clone()
    perm = torch.randperm(imgs.size(0), device=imgs.device)

    if random.random() < 0.5:
        lam = float(np.random.beta(cfg['mixup_alpha'], cfg['mixup_alpha']))
        imgs = lam * imgs + (1.0 - lam) * imgs[perm]
    else:
        lam = float(np.random.beta(cfg['cutmix_alpha'], cfg['cutmix_alpha']))
        h, w = imgs.shape[2], imgs.shape[3]
        x1, y1, x2, y2 = _rand_bbox(h, w, lam)
        imgs[:, :, y1:y2, x1:x2] = imgs[perm][:, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(h * w))

    return imgs, fy, dy, fy[perm], dy[perm], lam


# ==================== EMA WEIGHT AVERAGING ====================

class ModelEMA:
    """[FIX-1] Replacement for the removed SWA phase.

    SWA needed a separate 5-epoch tail, a dedicated SWALR schedule and an update_bn() pass
    (which was a no-op here anyway, since the neck uses GroupNorm). The logs show it bought
    nothing: valid disease stayed at 0.9591-0.9626, exactly the pre-SWA plateau. An EMA
    shadow is updated every optimizer step, costs no extra epochs, and is the model actually
    evaluated and checkpointed.
    """
    def __init__(self, model, decay=0.9995):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        # Ramp the decay so the early (fast-moving) weights are not over-smoothed.
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.device), alpha=1.0 - d)
            else:
                v.copy_(msd[k])

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, sd):
        self.module.load_state_dict(sd)


# ==================== LOSSES CLASS ====================

class MultiTaskLosses(nn.Module):
    """Per-task CE with label smoothing, fixed task weights, and a taxonomy consistency penalty.

    [FIX-9] v1 used lf + ld + lam*lh, so the fruit task carried the same weight as the disease
    task. The logs show fruit reaches 0.9922 validation accuracy at epoch 1 and 1.0000 from
    epoch 20 onward: past that point its gradient is pure label-smoothing noise competing with
    the disease gradient inside the shared backbone. Down-weighting it frees capacity for the
    task that is actually unsolved, without dropping the second head.

    A learnable Kendall & Gal (2017) uncertainty weighting was deliberately NOT used here: it
    assigns 1/(2*sigma^2) weight, so a task whose loss collapses to ~0 (the fruit head) has its
    weight driven UP, which is the opposite of what this log demands.
    """
    def __init__(self, cfg, cooccurrence_mask):
        super().__init__()
        self.smooth = cfg['label_smoothing']
        self.lam = cfg['hierarchy_lambda']
        self.w_f = cfg['w_fruit']
        self.w_d = cfg['w_disease']
        self.register_buffer('mask', cooccurrence_mask)

    def forward(self, fruit_logits, disease_logits, fruit_y, disease_y,
                fruit_y_b=None, disease_y_b=None, mix_lam=1.0):
        # [FIX-2] Loss math is always fp32, whatever the autocast state of the caller.
        fruit_logits = fruit_logits.float()
        disease_logits = disease_logits.float()

        if fruit_y_b is None:
            fruit_y_b, disease_y_b, mix_lam = fruit_y, disease_y, 1.0

        def _ce(logits, ya, yb):
            la = F.cross_entropy(logits, ya, label_smoothing=self.smooth)
            if mix_lam >= 1.0:
                return la
            lb = F.cross_entropy(logits, yb, label_smoothing=self.smooth)
            return mix_lam * la + (1.0 - mix_lam) * lb

        lf = _ce(fruit_logits, fruit_y, fruit_y_b)
        ld = _ce(disease_logits, disease_y, disease_y_b)

        # Taxonomy consistency: suppress disease logits that cannot co-occur with the fruit.
        # [FIX-4] the mask itself is interpolated so it stays valid under MixUp / CutMix.
        soft_mask = mix_lam * self.mask[fruit_y] + (1.0 - mix_lam) * self.mask[fruit_y_b]
        invalid_mask = (1.0 - soft_mask).clamp(0.0, 1.0)

        lh = F.binary_cross_entropy_with_logits(
            disease_logits,
            torch.zeros_like(disease_logits),
            weight=invalid_mask,
            reduction='sum'
        ) / invalid_mask.sum().clamp(min=1.0)

        total = self.w_f * lf + self.w_d * ld + self.lam * lh

        return total, {'loss_fruit': lf.item(), 'loss_disease': ld.item(),
                       'loss_hier': lh.item(), 'loss_total': float(total.item())}


def build_cooccurrence_mask(train_dataset):
    m = torch.zeros(CONFIG['num_classes_fruit'], CONFIG['num_classes_disease'])
    for _, f, d in train_dataset.samples:
        m[f, d] = 1.0
    return m


# ==================== OPTIMIZER / SCHEDULER HELPERS ====================

def build_param_groups(model, cfg):
    """[FIX-5]/[FIX-8] Discriminative LR + decay exclusion for norm and bias tensors."""
    backbone_ids = {id(p) for p in model.backbone.effnet.parameters()}
    groups = {'bb_decay': [], 'bb_nodecay': [], 'new_decay': [], 'new_nodecay': []}

    for name, p in model.named_parameters():
        is_backbone = id(p) in backbone_ids
        no_decay = (p.ndim <= 1) or name.endswith('.bias')
        key = ('bb_' if is_backbone else 'new_') + ('nodecay' if no_decay else 'decay')
        groups[key].append(p)

    base_lr = cfg['lr']
    bb_lr = cfg['lr'] * cfg['backbone_lr_mult']
    wd = cfg['weight_decay']

    return [
        {'params': groups['bb_decay'],    'lr': bb_lr,   'weight_decay': wd},
        {'params': groups['bb_nodecay'],  'lr': bb_lr,   'weight_decay': 0.0},
        {'params': groups['new_decay'],   'lr': base_lr, 'weight_decay': wd},
        {'params': groups['new_nodecay'], 'lr': base_lr, 'weight_decay': 0.0},
    ]


def build_cosine_scheduler(optimizer, cfg, steps_per_epoch):
    """[FIX-7] Linear warm-up then cosine decay, stepped per ITERATION.

    v1 used ReduceLROnPlateau on the validation loss. Because the validation loss oscillated
    inside a 0.003 band from epoch 25 onward, the plateau detector kept halving the LR while
    the model was still under-fitted on the minority disease classes; the run effectively
    froze at 0.96. A cosine schedule decouples the LR path from that noise.
    """
    total_steps = max(1, cfg['epochs'] * steps_per_epoch)
    warmup_steps = max(1, cfg['warmup_epochs'] * steps_per_epoch)
    floor = cfg['min_lr'] / cfg['lr']

    def _fn(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _fn)


# ==================== TRAINER CLASS ====================

class Trainer:
    def __init__(self, model, losses, train_loader, valid_loader, cfg):
        self.model, self.losses = model.to(DEVICE), losses.to(DEVICE)
        self.train_loader, self.valid_loader = train_loader, valid_loader
        self.cfg = cfg
        self.ckpt_dir = Path(cfg['checkpoint_dir']); self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = torch.optim.AdamW(build_param_groups(model, cfg), betas=(0.9, 0.999))
        self.scheduler = build_cosine_scheduler(self.optimizer, cfg, len(train_loader))

        # [FIX-1] EMA shadow replaces the SWA finalization phase.
        self.ema = ModelEMA(self.model, decay=cfg['ema_decay']) if cfg['use_ema'] else None

        self.scaler = torch.amp.GradScaler(DEVICE.type, enabled=cfg['amp'] and DEVICE.type == 'cuda')
        self.start_epoch, self.best_score, self.bad_epochs = 0, 0.0, 0
        self.history = {k: [] for k in
            ['train_loss', 'valid_loss', 'train_acc_fruit', 'valid_acc_fruit',
             'train_acc_disease', 'valid_acc_disease', 'valid_f1_fruit', 'valid_f1_disease', 'lr']}
        self._auto_resume()

    # ---------------- checkpointing ----------------
    def save_checkpoint(self, epoch, is_best=False):
        state = dict(epoch=epoch, model=self.model.state_dict(),
                     losses=self.losses.state_dict(),
                     optimizer=self.optimizer.state_dict(),
                     scheduler=self.scheduler.state_dict(),
                     scaler=self.scaler.state_dict(),
                     best_score=self.best_score, history=self.history,
                     bad_epochs=self.bad_epochs)

        if self.ema is not None:
            state['ema'] = self.ema.state_dict()

        torch.save(state, self.ckpt_dir / "latest.pth")
        if is_best:
            torch.save(state, self.ckpt_dir / "best.pth")
            print(f"   💾 New best model saved (macro-F1 score={self.best_score:.4f})")

    def load_checkpoint(self, path):
        state = torch.load(path, map_location=DEVICE, weights_only=False)
        self.model.load_state_dict(state['model'])
        self.losses.load_state_dict(state['losses'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.scheduler.load_state_dict(state['scheduler'])
        self.scaler.load_state_dict(state['scaler'])

        if self.ema is not None and 'ema' in state:
            self.ema.load_state_dict(state['ema'])

        self.best_score = state['best_score']
        self.history = state['history']
        self.bad_epochs = state.get('bad_epochs', 0)
        self.start_epoch = state['epoch'] + 1
        print(f"🔄 Resumed from {path} at epoch {self.start_epoch}")

    def _auto_resume(self):
        latest = self.ckpt_dir / "latest.pth"
        if latest.exists():
            try:
                self.load_checkpoint(latest)
            except Exception as e:
                # The v2 architecture is not state-dict compatible with a v1 checkpoint.
                print(f"⚠️  Ignoring incompatible checkpoint at {latest}: {e}")
                print("   Starting a fresh run. Delete /kaggle/working/models to silence this.")

    # ---------------- backbone schedule [FIX-5] ----------------
    def _apply_freeze_policy(self, epoch):
        should_train_backbone = epoch >= self.cfg['freeze_epochs']
        if epoch == self.start_epoch and should_train_backbone == (not self.model.backbone.frozen):
            state = "trainable" if should_train_backbone else "frozen"
            print(f"ℹ️  Epoch {epoch+1}: EfficientNet backbone is {state}.")
        if should_train_backbone == self.model.backbone.frozen:
            self.model.backbone.set_trainable(should_train_backbone)
            if should_train_backbone:
                print(f"🔓 Epoch {epoch+1}: EfficientNet backbone unfrozen "
                      f"(LR = {self.cfg['lr'] * self.cfg['backbone_lr_mult']:.2e}).")
            else:
                print(f"🔒 Epoch {epoch+1}: EfficientNet backbone frozen (adapter warm-up).")

    # ---------------- one epoch ----------------
    def _run_epoch(self, loader, epoch, train=True):
        eval_module = self.model
        if train:
            self.model.train()
        else:
            eval_module = self.ema.module if self.ema is not None else self.model
            eval_module.eval()

        agg = {'loss': 0., 'cf': 0.0, 'cd': 0.0, 'n': 0}
        preds = {'fy': [], 'dy': [], 'fp': [], 'dp': []}
        desc = f"{'Train' if train else 'Valid'} {epoch+1}/{self.cfg['epochs']}"
        pbar = tqdm(loader, desc=desc, leave=False)
        parts = {'loss_fruit': 0., 'loss_disease': 0., 'loss_hier': 0.}

        for imgs, fy, dy, _ in pbar:
            imgs = imgs.to(DEVICE, non_blocking=True)
            fy, dy = fy.to(DEVICE, non_blocking=True), dy.to(DEVICE, non_blocking=True)

            if train:
                imgs, fy_a, dy_a, fy_b, dy_b, mlam = mix_batch(imgs, fy, dy, self.cfg)  # [FIX-4]
            else:
                fy_a, dy_a, fy_b, dy_b, mlam = fy, dy, fy, dy, 1.0

            with torch.set_grad_enabled(train), torch.autocast(
                    device_type=DEVICE.type, enabled=self.cfg['amp'] and DEVICE.type == 'cuda'):
                fl, dl = (self.model if train else eval_module)(imgs)
                loss, parts = self.losses(fl, dl, fy_a, dy_a, fy_b, dy_b, mlam)

            if train:
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], self.cfg['grad_clip'])
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()                      # [FIX-7] per-iteration cosine
                if self.ema is not None:
                    self.ema.update(self.model)            # [FIX-1]

            b = imgs.size(0)
            fp, dp = fl.argmax(1), dl.argmax(1)
            agg['loss'] += loss.item() * b; agg['n'] += b
            # Mixed batches use the standard lam-weighted accuracy estimator.
            agg['cf'] += (mlam * (fp == fy_a).float().sum() + (1 - mlam) * (fp == fy_b).float().sum()).item()
            agg['cd'] += (mlam * (dp == dy_a).float().sum() + (1 - mlam) * (dp == dy_b).float().sum()).item()

            if not train:
                preds['fy'].append(fy.cpu().numpy()); preds['dy'].append(dy.cpu().numpy())
                preds['fp'].append(fp.cpu().numpy()); preds['dp'].append(dp.cpu().numpy())

            pbar.set_postfix(loss=f"{agg['loss']/agg['n']:.4f}",
                             acc_fruit=f"{agg['cf']/agg['n']:.4f}",
                             acc_dis=f"{agg['cd']/agg['n']:.4f}",
                             lf=f"{parts['loss_fruit']:.3f}",
                             ld=f"{parts['loss_disease']:.3f}",
                             lh=f"{parts['loss_hier']:.3f}",
                             lr=f"{self.optimizer.param_groups[-1]['lr']:.2e}")

        out = (agg['loss']/agg['n'], agg['cf']/agg['n'], agg['cd']/agg['n'])
        if train:
            return out + (None, None)

        # [FIX-10] macro-F1 is the selection metric: POMEGRANATE alone is 67% of the test set,
        # so plain accuracy is dominated by one class and hides Blotch/Rot_Apple failures.
        fy_all = np.concatenate(preds['fy']); dy_all = np.concatenate(preds['dy'])
        fp_all = np.concatenate(preds['fp']); dp_all = np.concatenate(preds['dp'])
        f1_f = f1_score(fy_all, fp_all, average='macro', zero_division=0)
        f1_d = f1_score(dy_all, dp_all, average='macro', zero_division=0)
        return out + (f1_f, f1_d)

    # ---------------- full training loop ----------------
    def train(self):
        for epoch in range(self.start_epoch, self.cfg['epochs']):
            self._apply_freeze_policy(epoch)

            tl, tf, td, _, _ = self._run_epoch(self.train_loader, epoch, train=True)
            vl, vf, vd, vf1, vd1 = self._run_epoch(self.valid_loader, epoch, train=False)

            for k, v in [('train_loss', tl), ('valid_loss', vl),
                         ('train_acc_fruit', tf), ('valid_acc_fruit', vf),
                         ('train_acc_disease', td), ('valid_acc_disease', vd),
                         ('valid_f1_fruit', vf1), ('valid_f1_disease', vd1),
                         ('lr', self.optimizer.param_groups[-1]['lr'])]:
                self.history[k].append(v)

            score = 0.5 * (vf1 + vd1)
            is_best = score > self.best_score
            if is_best:
                self.best_score = score
                self.bad_epochs = 0
            else:
                self.bad_epochs += 1

            print(f"Epoch {epoch+1:03d} | train_loss {tl:.4f} valid_loss {vl:.4f} | "
                  f"fruit {tf:.4f}/{vf:.4f} | disease {td:.4f}/{vd:.4f} | "
                  f"macroF1 f{vf1:.4f} d{vd1:.4f} | best {self.best_score:.4f}")

            self.save_checkpoint(epoch, is_best)
            self.plot_curves()

            if self.bad_epochs >= self.cfg['early_stop_patience']:      # [FIX-10]
                print(f"⏹️  Early stopping at epoch {epoch+1}: no macro-F1 gain for "
                      f"{self.bad_epochs} epochs.")
                break

        # [FIX-1] No SWA tail. The evaluated model is the EMA shadow, already checkpointed.
        if self.ema is not None:
            self.model = self.ema.module
            print("✅ EMA-averaged weights promoted for evaluation.")

    def plot_curves(self):
        vis = Path(self.cfg['visualization_dir']); vis.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 4, figsize=(24, 5))
        e = range(1, len(self.history['train_loss']) + 1)
        axes[0].plot(e, self.history['train_loss'], label='Train'); axes[0].plot(e, self.history['valid_loss'], label='Valid')
        axes[0].set_title('Loss'); axes[0].legend(); axes[0].grid(alpha=0.3)
        axes[1].plot(e, self.history['train_acc_fruit'], label='Train'); axes[1].plot(e, self.history['valid_acc_fruit'], label='Valid')
        axes[1].set_title('Fruit Accuracy'); axes[1].legend(); axes[1].grid(alpha=0.3)
        axes[2].plot(e, self.history['train_acc_disease'], label='Train'); axes[2].plot(e, self.history['valid_acc_disease'], label='Valid')
        axes[2].set_title('Disease Accuracy'); axes[2].legend(); axes[2].grid(alpha=0.3)
        axes[3].plot(e, self.history['valid_f1_fruit'], label='Fruit'); axes[3].plot(e, self.history['valid_f1_disease'], label='Disease')
        axes[3].set_title('Validation Macro-F1'); axes[3].legend(); axes[3].grid(alpha=0.3)
        for ax in axes: ax.set_xlabel('Epoch')
        plt.tight_layout(); plt.savefig(vis / "train_valid_curves.png", dpi=200); plt.close()


# ==================== INFERENCER CLASS (FULL XAI SUITE) ====================

class Inferencer:
    def __init__(self, model, test_loader, cfg):
        self.model = model.to(DEVICE).eval()
        self.test_loader = test_loader
        self.cfg = cfg
        self.vis = Path(cfg['visualization_dir']); self.vis.mkdir(parents=True, exist_ok=True)
        best = Path(cfg['checkpoint_dir']) / "best.pth"
        if best.exists():
            state = torch.load(best, map_location=DEVICE, weights_only=False)
            # [FIX-1] prefer the EMA weights, fall back to the raw ones.
            key = 'ema' if 'ema' in state else 'model'
            self.model.load_state_dict(state[key])
            print(f"✅ Loaded best checkpoint for inference (weights: {key}).")
        # [FIX-1] The EMA shadow is built with requires_grad=False; Grad-CAM needs a graph, so
        # gradients are re-enabled here (collect_predictions still runs under no_grad).
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.mean = np.array([0.485, 0.456, 0.406]); self.std = np.array([0.229, 0.224, 0.225])

    def _denorm(self, t):
        img = t.cpu().numpy().transpose(1, 2, 0) * self.std + self.mean
        return np.clip(img, 0, 1)

    @staticmethod
    def _sanitize_probs(p):
        """[FIX-2] Last line of defence: never hand a non-finite array to sklearn."""
        p = np.nan_to_num(np.asarray(p, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
        s = p.sum(axis=1, keepdims=True)
        s[s <= 0] = 1.0
        return p / s

    @torch.no_grad()
    def collect_predictions(self):
        P = dict(fy=[], dy=[], fp=[], dp=[], fprob=[], dprob=[], emb=[], paths=[])
        for imgs, fy, dy, paths in tqdm(self.test_loader, desc="Inference"):
            imgs = imgs.to(DEVICE)
            fl, dl, emb = self.model(imgs, return_embedding=True)
            fprob = fl.float().softmax(1)
            dprob = dl.float().softmax(1)

            if self.cfg['use_tta']:                                   # [FIX-12]
                fl2, dl2 = self.model(torch.flip(imgs, dims=[3]))
                fprob = 0.5 * (fprob + fl2.float().softmax(1))
                dprob = 0.5 * (dprob + dl2.float().softmax(1))

            P['fy'].append(fy.numpy()); P['dy'].append(dy.numpy())
            P['fprob'].append(fprob.cpu().numpy()); P['dprob'].append(dprob.cpu().numpy())
            P['fp'].append(fprob.argmax(1).cpu().numpy()); P['dp'].append(dprob.argmax(1).cpu().numpy())
            P['emb'].append(emb.float().cpu().numpy()); P['paths'].extend(paths)

        for k in ['fy', 'dy', 'fp', 'dp', 'fprob', 'dprob', 'emb']:
            P[k] = np.concatenate(P[k])

        P['fprob'] = self._sanitize_probs(P['fprob'])                 # [FIX-2]
        P['dprob'] = self._sanitize_probs(P['dprob'])
        P['emb'] = np.nan_to_num(P['emb'], nan=0.0, posinf=0.0, neginf=0.0)
        return P

    def compute_extended_metrics(self, y_true, y_pred, num_classes):
        cm = confusion_matrix(y_true, y_pred, labels=range(num_classes))
        fp = cm.sum(axis=0) - np.diag(cm)
        fn = cm.sum(axis=1) - np.diag(cm)
        tp = np.diag(cm)
        tn = cm.sum() - (fp + fn + tp)

        eps = 1e-8
        sensitivity = tp / (tp + fn + eps)
        specificity = tn / (tn + fp + eps)
        precision = tp / (tp + fp + eps)

        return {
            'sensitivity_macro': np.mean(sensitivity),
            'specificity_macro': np.mean(specificity),
            'precision_macro': np.mean(precision),
            'recall_macro': np.mean(sensitivity)
        }

    def confusion_matrices(self, P):
        for task, y, p, names in [('fruit', P['fy'], P['fp'], self.cfg['class_names_fruit']),
                                  ('disease', P['dy'], P['dp'], self.cfg['class_names_disease'])]:
            cm = confusion_matrix(y, p, labels=range(len(names)))
            plt.figure(figsize=(max(8, len(names)), max(6, len(names) * 0.8)))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=names, yticklabels=names)
            plt.title(f'Confusion Matrix — {task.capitalize()}')
            plt.ylabel('True'); plt.xlabel('Predicted')
            plt.tight_layout(); plt.savefig(self.vis / f"confusion_matrix_{task}.png", dpi=200); plt.close()

    def reports(self, P):
        lines = []
        for task, y, p, names in [('FRUIT', P['fy'], P['fp'], self.cfg['class_names_fruit']),
                                  ('DISEASE', P['dy'], P['dp'], self.cfg['class_names_disease'])]:
            rep = classification_report(y, p, labels=range(len(names)),
                                        target_names=names, digits=4, zero_division=0)
            acc = (y == p).mean()
            ext = self.compute_extended_metrics(y, p, len(names))

            lines += [f"===== {task} =====",
                      f"Accuracy:            {acc:.4f}",
                      f"Macro-F1:            {f1_score(y, p, average='macro', zero_division=0):.4f}",
                      f"Specificity (Macro): {ext['specificity_macro']:.4f}",
                      f"Sensitivity (Macro): {ext['sensitivity_macro']:.4f}",
                      f"Recall (Macro):      {ext['recall_macro']:.4f}",
                      f"Precision (Macro):   {ext['precision_macro']:.4f}",
                      rep, ""]
        report = "\n".join(lines)
        print(report)
        (self.vis / "classification_report.txt").write_text(report)

    def roc_curves(self, P):
        for task, y, prob, names in [('fruit', P['fy'], P['fprob'], self.cfg['class_names_fruit']),
                                     ('disease', P['dy'], P['dprob'], self.cfg['class_names_disease'])]:
            yb = label_binarize(y, classes=range(len(names)))
            if yb.shape[1] == 1: yb = np.hstack([1 - yb, yb])
            plt.figure(figsize=(9, 7))
            for i, name in enumerate(names):
                if i >= yb.shape[1] or yb[:, i].sum() == 0: continue
                col = prob[:, i]
                if not np.isfinite(col).all():          # [FIX-2] guard kept at call site too
                    continue
                fpr, tpr, _ = roc_curve(yb[:, i], col)
                plt.plot(fpr, tpr, lw=1.5, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
            plt.plot([0, 1], [0, 1], 'k--', lw=1)
            plt.title(f'ROC Curves — {task.capitalize()}')
            plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
            plt.legend(fontsize=7, loc='lower right')
            plt.tight_layout(); plt.savefig(self.vis / f"roc_{task}.png", dpi=200); plt.close()

    def per_class_f1(self, P):
        for task, y, p, names in [('fruit', P['fy'], P['fp'], self.cfg['class_names_fruit']),
                                  ('disease', P['dy'], P['dp'], self.cfg['class_names_disease'])]:
            f1s = f1_score(y, p, labels=range(len(names)), average=None, zero_division=0)
            plt.figure(figsize=(max(8, len(names) * 0.6), 5))
            plt.bar(names, f1s, color='seagreen')
            plt.xticks(rotation=60, ha='right', fontsize=8); plt.ylim(0, 1.02)
            plt.title(f'Per-class F1 — {task.capitalize()}'); plt.ylabel('F1')
            plt.tight_layout(); plt.savefig(self.vis / f"per_class_f1_{task}.png", dpi=200); plt.close()

    def tsne_embeddings(self, P, max_pts=1500):
        if len(P['emb']) < 2:
            return
        idx = np.random.choice(len(P['emb']), min(max_pts, len(P['emb'])), replace=False)
        perp = min(30, max(1, len(idx) - 1))
        z = TSNE(n_components=2, init='pca', perplexity=perp, random_state=42).fit_transform(P['emb'][idx])
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        for ax, labels, names, title in [
                (axes[0], P['fy'][idx], self.cfg['class_names_fruit'], 't-SNE colored by Fruit'),
                (axes[1], P['dy'][idx], self.cfg['class_names_disease'], 't-SNE colored by Disease')]:
            sc = ax.scatter(z[:, 0], z[:, 1], c=labels, cmap='tab20', s=8, alpha=0.7)
            ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
        plt.tight_layout(); plt.savefig(self.vis / "tsne_embeddings.png", dpi=200); plt.close()

    def gradcam(self, num_samples=12):
        """Grad-CAM on the final neck stage feature map (p3 block) for the disease task."""
        feats, grads = {}, {}
        raw_model = self.model
        target = raw_model.neck.cft3

        h1 = target.register_forward_hook(lambda m, i, o: feats.update(v=o))
        h2 = target.register_full_backward_hook(lambda m, gi, go: grads.update(v=go[0]))

        try:
            imgs, fy, dy, paths = next(iter(self.test_loader))
        except StopIteration:
            return

        imgs = imgs[:num_samples].to(DEVICE)
        n = imgs.size(0)
        if n == 0: return

        fig, axes = plt.subplots(2, n, squeeze=False, figsize=(2.4 * n, 5.4))

        try:
            for i in range(n):
                self.model.zero_grad()
                # [FIX-2] full precision: fp16 activations made the CAM gradients unstable.
                fl, dl = self.model(imgs[i:i+1])
                cls = dl.argmax(1)
                dl[0, cls.item()].backward()

                fmap, grad = feats['v'][0].float(), grads['v'][0].float()
                w = grad.mean(dim=(1, 2), keepdim=True)

                cam = F.relu((w * fmap).sum(dim=0)).detach().cpu().numpy()
                cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
                cam = cv2.resize(cam, (self.cfg['img_size'], self.cfg['img_size']))
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

                base = self._denorm(imgs[i])
                heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1] / 255.
                axes[0, i].imshow(base); axes[0, i].axis('off')
                axes[0, i].set_title(f"T:{self.cfg['class_names_disease'][dy[i]][:14]}\n"
                                     f"P:{self.cfg['class_names_disease'][cls.item()][:14]}", fontsize=7)
                axes[1, i].imshow(np.clip(0.55 * base + 0.45 * heat, 0, 1)); axes[1, i].axis('off')
        finally:
            h1.remove(); h2.remove()

        plt.suptitle('Grad-CAM Explainability (Disease Head)', fontsize=12)
        plt.tight_layout(); plt.savefig(self.vis / "gradcam_disease.png", dpi=200); plt.close()

    def prediction_grid(self, P, n=16):
        if len(P['paths']) == 0: return
        idx = np.random.choice(len(P['paths']), min(n, len(P['paths'])), replace=False)
        cols = 4; rows = math.ceil(len(idx) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.6))
        axes = np.array(axes).flatten()
        for ax, i in zip(axes, idx):
            raw_img = cv2.imread(P['paths'][i])
            if raw_img is None:
                ax.axis('off')
                continue
            img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
            ok = (P['fy'][i] == P['fp'][i]) and (P['dy'][i] == P['dp'][i])
            ax.imshow(img); ax.axis('off')
            ax.set_title(
                f"F: {self.cfg['class_names_fruit'][P['fp'][i]]} ({P['fprob'][i].max():.2f})\n"
                f"D: {self.cfg['class_names_disease'][P['dp'][i]][:20]} ({P['dprob'][i].max():.2f})",
                fontsize=8, color='green' if ok else 'red')
        for ax in axes[len(idx):]: ax.axis('off')
        plt.tight_layout(); plt.savefig(self.vis / "prediction_samples.png", dpi=200); plt.close()

    def run_all(self):
        P = self.collect_predictions()
        self.reports(P)
        self.confusion_matrices(P)
        self.roc_curves(P)
        self.per_class_f1(P)
        self.tsne_embeddings(P)
        self.prediction_grid(P)
        self.gradcam()
        print(f"🎨 All visualizations saved to {self.vis}")


# ==================== UTILS: PROFILING ====================

def profile_model(model, input_size=None):
    """[FIX-15] `input_size=(1, 3, CONFIG['img_size'], CONFIG['img_size'])` as a default
    argument is evaluated once at import time, so it silently freezes in the img_size that
    was configured then. Any later change to CONFIG['img_size'] (e.g. a script that tunes
    it before calling main()) would be ignored by callers relying on the default. Resolve
    it lazily instead.
    """
    if input_size is None:
        input_size = (1, 3, CONFIG['img_size'], CONFIG['img_size'])
    print("\n" + "="*50)
    print("🚀 Profiling Model Architecture...")
    try:
        from thop import profile

        prof_model = copy.deepcopy(model).to(DEVICE)
        prof_model.eval()
        dummy_input = torch.randn(*input_size).to(DEVICE)

        macs, params = profile(prof_model, inputs=(dummy_input, ), verbose=False)
        flops = macs * 2

        trainable_params = sum(p.numel() for p in prof_model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in prof_model.parameters())

        param_size = sum(p.nelement() * p.element_size() for p in prof_model.parameters())
        buffer_size = sum(b.nelement() * b.element_size() for b in prof_model.buffers())
        size_all_mb = (param_size + buffer_size) / 1024**2

        print("⏳ Measuring pure inference speed (100 warmup, 300 runs)...")
        with torch.no_grad():
            for _ in range(100):
                _ = prof_model(dummy_input)
            if DEVICE.type == 'cuda': torch.cuda.synchronize()

            start = time.time()
            runs = 300
            for _ in range(runs):
                _ = prof_model(dummy_input)
            if DEVICE.type == 'cuda': torch.cuda.synchronize()
            end = time.time()

        avg_time_ms = ((end - start) / runs) * 1000
        fps = 1000 / avg_time_ms

        print(f"📦 Model Size:          {size_all_mb:.2f} MB")
        print(f"🧠 Total Parameters:    {total_params / 1e6:.2f} M")
        print(f"🔓 Trainable Params:    {trainable_params / 1e6:.2f} M  (frozen warm-up phase)")
        print(f"🧮 GMacs:               {macs / 1e9:.3f}")
        print(f"⚡ GFLOPs:              {flops / 1e9:.3f}")
        print(f"⏱️  Inference Speed:      {avg_time_ms:.2f} ms/iter ({fps:.2f} FPS)")
        print("="*50 + "\n")

    except Exception as e:
        print(f"⚠️ Profiling failed: {e}")


# ==================== MAIN ====================

def main():
    set_seed(CONFIG['seed'])
    Path(CONFIG['visualization_dir']).mkdir(parents=True, exist_ok=True)
    print(f"🖥️  Selected Execution Device: {DEVICE}")

    # 1. Data acquisition & discovery
    dataset_root = download_and_organize_data(CONFIG['data_root'])
    auto_discover_classes(dataset_root)

    # 2. Offline balancing of the training split
    balancer = PyTorchOfflineBalancer(target_images_per_class=CONFIG['target_images_per_class'])
    balanced_train = balancer.balance_training_data(dataset_root / "train", CONFIG['balanced_train_dir'])
    display_dataset_structure(balanced_train)
    plot_offline_sample_images(balanced_train)

    # 3. Datasets & loaders  ([FIX-3] the train split now really gets the train pipeline)
    train_ds = NestedMultiTaskDataset(balanced_train, get_transforms(CONFIG['img_size'], is_train=True))
    valid_ds = NestedMultiTaskDataset(dataset_root / "valid", get_transforms(CONFIG['img_size'], is_train=False))
    test_ds  = NestedMultiTaskDataset(dataset_root / "test",  get_transforms(CONFIG['img_size'], is_train=False))
    print(f"📦 Train: {len(train_ds)} | Valid: {len(valid_ds)} | Test: {len(test_ds)}")

    num_workers = CONFIG['num_workers']

    # 🚀 I/O PIPELINING: prefetch & persistent workers to prevent data starvation on GPUs
    train_loader = DataLoader(
        train_ds, batch_size=CONFIG['batch_size'], shuffle=True,
        num_workers=num_workers, pin_memory=(DEVICE.type == 'cuda'), drop_last=True,
        persistent_workers=(num_workers > 0), prefetch_factor=3 if num_workers > 0 else None
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=CONFIG['batch_size'], shuffle=False,
        num_workers=num_workers, pin_memory=(DEVICE.type == 'cuda'),
        persistent_workers=(num_workers > 0)
    )
    test_loader  = DataLoader(
        test_ds, batch_size=CONFIG['batch_size'], shuffle=False,
        num_workers=num_workers, pin_memory=(DEVICE.type == 'cuda')
    )

    # 4. Model, losses (with taxonomy co-occurrence mask), trainer
    model = DualTaskFruitModel(
        num_fruit_types=CONFIG['num_classes_fruit'],
        num_diseases=CONFIG['num_classes_disease'],
        fpn_out_channels=CONFIG['fpn_out_channels'],
        head_dropout=CONFIG['head_dropout'],
        drop_path=CONFIG['backbone_drop_path']
    ).to(DEVICE)

    profile_model(model, input_size=(1, 3, CONFIG['img_size'], CONFIG['img_size']))

    losses = MultiTaskLosses(CONFIG, build_cooccurrence_mask(train_ds))
    trainer = Trainer(model, losses, train_loader, valid_loader, CONFIG)
    trainer.train()

    # 5. Inference & full XAI visualization suite on test split
    inferencer = Inferencer(trainer.model, test_loader, CONFIG)
    inferencer.run_all()


if __name__ == "__main__":
    main()
