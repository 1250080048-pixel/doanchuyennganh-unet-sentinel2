import json
import shutil
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="tiếp tục từ outputs/best_model.pth")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="số epoch huấn luyện thêm")
    ap.add_argument("--lr", type=float, default=LR, help="tốc độ học")
    args = ap.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Thiết bị:", device)

    img, lbl = load_scene()
    mean, std = band_stats(img, TRAIN_ROWS)
    json.dump({"mean": mean.tolist(), "std": std.tolist()},
              open(OUT_DIR / "norm.json", "w"), indent=2)
    img = normalize(img, mean, std)

    W = img.shape[2]
    train_coords = windows(TRAIN_ROWS, W)
    val_coords = windows(VAL_ROWS, W)
    print("Số patch huấn luyện:", len(train_coords), "| kiểm tra:", len(val_coords))

    train_dl = DataLoader(PatchDataset(img, lbl, train_coords, augment=True),
                          batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(PatchDataset(img, lbl, val_coords), batch_size=BATCH)

    model = build_model().to(device)
    history_path = OUT_DIR / "train_history.json"
    history, best_iou, start_ep = [], -1.0, 1

    if args.resume:
        model.load_state_dict(torch.load(OUT_DIR / "best_model.pth", map_location=device))
        if history_path.exists():
            history = json.load(open(history_path))
            best_iou = max(h["val_iou"] for h in history)
            start_ep = len(history) + 1
        shutil.copy(OUT_DIR / "best_model.pth", OUT_DIR / "best_model_truoc_resume.pth")
        print(f"Tiếp tục từ epoch {start_ep}, best val IoU hiện tại {best_iou:.4f}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(start_ep, start_ep + args.epochs):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        train_loss = total / len(train_dl.dataset)

        model.eval()
        P, G = [], []
        with torch.no_grad():
            for x, y in val_dl:
                p = torch.sigmoid(model(x.to(device))) > 0.5
                P.append(p.cpu().numpy())
                G.append(y.numpy())
        iou, f1 = iou_f1(np.concatenate(P), np.concatenate(G))
        history.append({"epoch": ep, "train_loss": train_loss, "val_iou": iou, "val_f1": f1})
        print(f"Epoch {ep:2d} | loss {train_loss:.4f} | val IoU {iou:.4f} | val F1 {f1:.4f}")

        if iou > best_iou:
            best_iou = iou
            torch.save(model.state_dict(), OUT_DIR / "best_model.pth")

    json.dump(history, open(history_path, "w"), indent=2)
    print("Xong. Best val IoU:", round(best_iou, 4), "| đã lưu outputs/best_model.pth")


if __name__ == "__main__":
    main()