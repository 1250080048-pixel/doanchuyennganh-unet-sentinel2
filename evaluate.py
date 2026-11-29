import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch

from common import *
from src.postprocessing.morph import clean_mask


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_raw, lbl = load_scene()

    norm = json.load(open(OUT_DIR / "norm.json"))
    img = normalize(img_raw, np.array(norm["mean"]), np.array(norm["std"]))

    model = build_model()
    model.load_state_dict(torch.load(OUT_DIR / "best_model.pth", map_location=device))
    model.to(device)

    r0, r1 = TEST_ROWS
    prob = predict_region(model, img, TEST_ROWS, device)
    unet = prob > 0.5
    gt = lbl[r0:r1] > 0.5

    with rasterio.open(OUT_DIR / "mask_baseline.tif") as src:
        base = src.read(1)[r0:r1] > 0

    iou_u, f1_u = iou_f1(unet, gt)
    iou_b, f1_b = iou_f1(base, gt)

    unet_pp = clean_mask(unet)
    iou_p, f1_p = iou_f1(unet_pp, gt)

    results = {
        "vung_kiem_tra": {"hang": [r0, r1], "so_pixel": int(gt.size)},
        "ti_le_xay_dung_nhan": round(float(gt.mean()), 4),
        "ti_le_xay_dung_unet": round(float(unet.mean()), 4),
        "ti_le_xay_dung_unet_hau_xu_ly": round(float(unet_pp.mean()), 4),
        "ti_le_xay_dung_nguong_ndbi": round(float(base.mean()), 4),
        "unet": {"IoU": round(iou_u, 4), "F1": round(f1_u, 4)},
        "unet_hau_xu_ly": {"IoU": round(iou_p, 4), "F1": round(f1_p, 4)},
        "nguong_ndbi": {"IoU": round(iou_b, 4), "F1": round(f1_b, 4)},
    }
    json.dump(results, open(OUT_DIR / "results.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))

    rgb = img_raw[[2, 1, 0], r0:r1, :]
    rgb = np.clip(rgb / np.percentile(rgb, 98), 0, 1).transpose(1, 2, 0)

    panels = [
        (rgb, None, "(a) Ảnh màu thật Sentinel-2"),
        (gt, "gray", "(b) Nhãn sửa tay"),
        (unet, "gray", f"(c) U-Net (IoU = {iou_u:.3f}, F1 = {f1_u:.3f})"),
        (base, "gray", f"(d) Ngưỡng NDBI (IoU = {iou_b:.3f}, F1 = {f1_b:.3f})"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 5.5))
    for ax, (data, cmap, title) in zip(axes.ravel(), panels):
        ax.imshow(data, cmap=cmap, aspect="auto")
        ax.set_title(title, fontsize=11, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.subplots_adjust(hspace=0.35, wspace=0.05)
    plt.savefig(OUT_DIR / "compare_test.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Đã lưu outputs/results.json và outputs/compare_test.png")


if __name__ == "__main__":
    main()