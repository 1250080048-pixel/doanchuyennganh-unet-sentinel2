import json
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.features import geometry_mask
from common import *


def main():
    device = torch.device("cpu")

    with rasterio.open("data/hcmc_cu_s2_v2.tif") as src:
        raw = src.read()
        profile = src.profile.copy()
        g = gpd.read_file("data/hcmc_cu_boundary_v2.geojson").to_crs(src.crs)
        outside = geometry_mask(g.geometry, out_shape=(src.height, src.width),
                                transform=src.transform, invert=False)

    inside = ~outside
    valid = (raw.sum(axis=0, dtype=np.int64) > 0) & inside
    n_in = int(inside.sum())
    n_valid = int(valid.sum())
    print("Kích thước:", raw.shape, "| trong ranh giới:", n_in, "| hợp lệ:", n_valid)

    arr = raw.astype(np.float32) / 10000.0
    del raw

    norm = json.load(open(OUT_DIR / "norm.json"))
    img = normalize(arr, np.array(norm["mean"]), np.array(norm["std"]))
    del arr

    model = build_model()
    model.load_state_dict(torch.load(OUT_DIR / "best_model.pth", map_location=device))
    model.to(device)

    H, W = img.shape[1], img.shape[2]
    prob = predict_region(model, img, (0, H), device)
    mask = ((prob > 0.5) & valid).astype("uint8")

    b_valid = int(mask.sum())
    print("Xây dựng trên pixel hợp lệ:", b_valid)
    print("Tỉ lệ xây dựng (trên pixel hợp lệ):", round(b_valid / n_valid, 4))
    print("Diện tích xây dựng (km²):", round(b_valid * 100 / 1e6, 2))
    print("Diện tích vùng hợp lệ (km²):", round(n_valid * 100 / 1e6, 2))

    profile.update(count=1, dtype="uint8", nodata=0, driver="GTiff", compress="deflate")
    out = OUT_DIR / "hcmc_mask_v2.tif"
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(mask, 1)
    print("Đã lưu", out)


if __name__ == "__main__":
    main()