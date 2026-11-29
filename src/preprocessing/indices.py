import numpy as np
import rasterio
from rasterio.io import MemoryFile

# Thứ tự băng trong file scene_utm.tif
BANDS = {"B02": 0, "B03": 1, "B04": 2, "B08": 3, "B11": 4, "B12": 5}

def load_file(path):
    with rasterio.open(path) as src:
        arr = src.read().astype("float32")
        profile = src.profile.copy()
    return _scale(arr), profile

def load_from_bytes(data: bytes):
    with MemoryFile(data) as mf:
        with mf.open() as src:
            arr = src.read().astype("float32")
            profile = src.profile.copy()
    return _scale(arr), profile

def _scale(arr):
    # Phản xạ L2A lưu dạng số nguyên 0-10000
    if np.nanmax(arr) > 2:
        arr = arr / 10000.0
    return arr

def indices(arr):
    eps = 1e-6
    b4 = arr[BANDS["B04"]]
    b8 = arr[BANDS["B08"]]
    b11 = arr[BANDS["B11"]]
    ndvi = (b8 - b4) / (b8 + b4 + eps)
    ndbi = (b11 - b8) / (b11 + b8 + eps)
    return ndvi, ndbi