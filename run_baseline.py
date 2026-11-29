import numpy as np
import rasterio
import matplotlib.pyplot as plt
from src.preprocessing.indices import load_file, indices
from src.baseline.threshold import built_mask

arr, profile = load_file("data/scene_utm.tif")
ndvi, ndbi = indices(arr)
mask, t = built_mask(ndvi, ndbi)
print("Ngưỡng Otsu:", round(float(t), 3), "| Tỉ lệ xây dựng:", round(float(mask.mean()), 3))

# Lưu mặt nạ thành GeoTIFF để mở trong QGIS
prof = profile.copy()
prof.update(count=1, dtype="uint8", nodata=0)
with rasterio.open("outputs/mask_baseline.tif", "w", **prof) as dst:
    dst.write(mask, 1)

# Ảnh xem nhanh
rgb = arr[[2, 1, 0]]
rgb = np.clip(rgb / np.percentile(rgb, 98), 0, 1).transpose(1, 2, 0)
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(rgb); ax[0].set_title("Ảnh màu thật")
ax[1].imshow(mask, cmap="gray"); ax[1].set_title("Khu vực xây dựng (ngưỡng)")
for a in ax:
    a.axis("off")
plt.savefig("outputs/preview.png", dpi=120, bbox_inches="tight")
print("Đã lưu outputs/mask_baseline.tif và outputs/preview.png")