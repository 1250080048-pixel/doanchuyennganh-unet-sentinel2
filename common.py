import random
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
IMG_PATH = ROOT / "data" / "scene_utm.tif"
LBL_PATH = ROOT / "data" / "label.tif"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Chia không gian theo hàng pixel, có khoảng trống giữa các vùng
TRAIN_ROWS = (0, 240)
VAL_ROWS = (280, 345)
TEST_ROWS = (385, 502)

PATCH = 64
STRIDE = 32
BATCH = 8
EPOCHS = 15
LR = 1e-4
SEED = 42
ENCODER = "resnet34"
ENCODER_WEIGHTS = "imagenet"  # đặt None nếu không tải được trọng số

bce = nn.BCEWithLogitsLoss()
dice = smp.losses.DiceLoss(mode="binary")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_scene():
    with rasterio.open(IMG_PATH) as src:
        img = src.read().astype(np.float32) / 10000.0
    with rasterio.open(LBL_PATH) as src:
        lbl = src.read(1).astype(np.float32)
    return img, lbl


def band_stats(img, rows):
    r0, r1 = rows
    region = img[:, r0:r1, :]
    mean = region.mean(axis=(1, 2))
    std = region.std(axis=(1, 2)) + 1e-6
    return mean, std


def normalize(img, mean, std):
    return ((img - mean[:, None, None]) / std[:, None, None]).astype(np.float32)


def windows(rows, width):
    r0, r1 = rows
    return [(r, c)
            for r in range(r0, r1 - PATCH + 1, STRIDE)
            for c in range(0, width - PATCH + 1, STRIDE)]


class PatchDataset(Dataset):
    def __init__(self, img, lbl, coords, augment=False):
        self.img, self.lbl, self.coords, self.augment = img, lbl, coords, augment

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        r, c = self.coords[i]
        x = self.img[:, r:r + PATCH, c:c + PATCH].copy()
        y = self.lbl[r:r + PATCH, c:c + PATCH].copy()
        if self.augment:
            k = random.randint(0, 3)
            x = np.rot90(x, k, axes=(1, 2))
            y = np.rot90(y, k)
            if random.random() < 0.5:
                x = x[:, :, ::-1]
                y = y[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(x))
        y = torch.from_numpy(np.ascontiguousarray(y)[None])
        return x, y


def loss_fn(logits, y):
    return bce(logits, y) + dice(logits, y)


def iou_f1(pred, gt):
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    iou = tp / (tp + fp + fn + 1e-9)
    f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
    return float(iou), float(f1)


def build_model():
    return smp.Unet(encoder_name=ENCODER,
                    encoder_weights=ENCODER_WEIGHTS,
                    in_channels=6,
                    classes=1)


@torch.no_grad()
def predict_region(model, img, rows, device):
    """Dự đoán xác suất cho cả vùng rows, ghép patch có chồng lấn và lấy trung bình."""
    r0, r1 = rows
    W = img.shape[2]
    H = r1 - r0
    acc = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    starts_r = sorted(set(list(range(r0, r1 - PATCH + 1, PATCH)) + [r1 - PATCH]))
    starts_c = sorted(set(list(range(0, W - PATCH + 1, PATCH)) + [W - PATCH]))
    model.eval()
    for r in starts_r:
        for c in starts_c:
            x = torch.from_numpy(img[:, r:r + PATCH, c:c + PATCH][None].copy()).to(device)
            p = torch.sigmoid(model(x))[0, 0].cpu().numpy()
            acc[r - r0:r - r0 + PATCH, c:c + PATCH] += p
            cnt[r - r0:r - r0 + PATCH, c:c + PATCH] += 1
    return acc / np.maximum(cnt, 1)