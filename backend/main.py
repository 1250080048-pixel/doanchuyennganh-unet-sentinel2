import sys, io, json, base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
from skimage.filters import threshold_otsu
from rasterio.io import MemoryFile
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from src.preprocessing.indices import load_from_bytes, indices
from common import normalize, predict_region, OUT_DIR

MAX_BYTES = 500 * 1024 * 1024
DEVICE = torch.device("cpu")
_model = None
_norm = None

app = FastAPI(title="Phân đoạn khu vực xây dựng từ Sentinel-2")


def get_unet():
    """Nạp mô hình một lần duy nhất khi có yêu cầu đầu tiên."""
    global _model, _norm
    if _model is None:
        _norm = json.load(open(OUT_DIR / "norm.json"))
        m = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                     in_channels=6, classes=1)
        m.load_state_dict(torch.load(OUT_DIR / "best_model.pth", map_location=DEVICE))
        m.eval()
        _model = m
    return _model, _norm


def segment(arr, valid, method):
    """Trả về (mặt nạ xây dựng chỉ trên pixel hợp lệ, ngưỡng hoặc None)."""
    if method == "unet":
        model, norm = get_unet()
        img = normalize(arr, np.array(norm["mean"]), np.array(norm["std"]))
        prob = predict_region(model, img, (0, arr.shape[1]), DEVICE)
        return ((prob > 0.5) & valid).astype(np.uint8), None
    ndvi, ndbi = indices(arr)
    t = float(threshold_otsu(ndbi[valid]))
    mask = (ndbi > t) & (ndvi < 0.2) & valid
    return mask.astype(np.uint8), t


def make_preview(arr, mask, valid, max_side=1500):
    """Ảnh xem trước: thu nhỏ trước khi vẽ để tránh tràn bộ nhớ."""
    H, W = valid.shape
    step = max(1, int(np.ceil(max(H, W) / max_side)))
    a = arr[:, ::step, ::step]
    m = mask[::step, ::step]
    v = valid[::step, ::step]

    rgb = a[[2, 1, 0]].copy()
    vals = rgb[:, v]
    lo, hi = np.percentile(vals, [2, 98]) if vals.size else (0.0, 1.0)
    rgb = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb[:, ~v] = 1.0
    rgb = rgb.transpose(1, 2, 0)

    disp = m.astype(np.float32)
    disp[~v] = 0.5

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(rgb)
    ax[0].set_title("Ảnh màu thật (trắng: không có dữ liệu)", fontsize=10)
    ax[1].imshow(disp, cmap="gray", vmin=0, vmax=1)
    ax[1].set_title("Khu vực xây dựng (xám: không có dữ liệu)", fontsize=10)
    for a_ in ax:
        a_.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def make_mask_geotiff(mask, valid, profile):
    out = mask.astype(np.uint8)
    out[~valid] = 255  # 255 = không có dữ liệu
    prof = profile.copy()
    prof.update(count=1, dtype="uint8", nodata=255, driver="GTiff")
    with MemoryFile() as mf:
        with mf.open(**prof) as dst:
            dst.write(out, 1)
        return base64.b64encode(mf.read()).decode()


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), method: str = Form("ndbi")):
    if method not in ("ndbi", "unet"):
        raise HTTPException(400, "Phương pháp không hợp lệ.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Tệp quá lớn (tối đa 500 MB).")
    try:
        arr, profile = load_from_bytes(data)
    except Exception:
        raise HTTPException(400, "Tệp không phải GeoTIFF hợp lệ.")
    if arr.shape[0] < 6:
        raise HTTPException(400, "Ảnh cần ít nhất 6 băng theo đúng thứ tự B02, B03, B04, B08, B11, B12.")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    valid = arr.sum(axis=0) > 0
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise HTTPException(400, "Ảnh không có pixel nào có dữ liệu.")
    if method == "unet" and (arr.shape[1] < 64 or arr.shape[2] < 64):
        raise HTTPException(400, "Ảnh quá nhỏ cho U-Net (tối thiểu 64 × 64 pixel).")

    mask, t = segment(arr, valid, method)
    built = int(mask.sum())

    crs = profile.get("crs")
    pixel_area = None
    if crs is not None and crs.is_projected:
        tr = profile["transform"]
        pixel_area = abs(tr.a * tr.e)

    def to_km2(n):
        return float(n * pixel_area / 1e6) if pixel_area else None

    return JSONResponse({
        "method": "U-Net" if method == "unet" else "Ngưỡng Otsu trên NDBI",
        "threshold": t,
        "valid_ratio": built / n_valid,
        "valid_pixels": n_valid,
        "coverage": n_valid / valid.size,
        "valid_km2": to_km2(n_valid),
        "built_km2": to_km2(built),
        "width": int(valid.shape[1]),
        "height": int(valid.shape[0]),
        "crs": str(crs) if crs else "Không xác định",
        "preview_png_base64": make_preview(arr, mask, valid),
        "mask_geotiff_base64": make_mask_geotiff(mask, valid, profile),
    })


app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")