"""Part 2 training: Swin-UNet with optional Gabor/LBP fusion.

    python train_part2.py --config configs/config_part2.yaml --feature none --out runs/part2/swin
    python train_part2.py --config configs/config_part2.yaml --feature gabor --out runs/part2/swin_gabor
    python train_part2.py --config configs/config_part2.yaml --feature lbp --out runs/part2/swin_lbp
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import random

import yaml

from src.dataset_part2 import SliceDataset
from src.features import extra_channels
from src.losses import CSSNetLoss
from src.metrics import dice_iou
from src.swin_unet import SwinUnet


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config_part2.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--feature", default=None, help="none | gabor | lbp")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max_epochs", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--num_workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.max_epochs:
        cfg["max_epochs"] = args.max_epochs
    if args.data_root:
        cfg["data_root"] = args.data_root
    if args.num_workers is not None:
        cfg["num_workers"] = args.num_workers
    feature = args.feature if args.feature is not None else cfg.get("feature", "none")
    if feature is None:
        feature = "none"
    cfg["feature"] = feature
    pretrained = (not args.no_pretrained) and bool(cfg.get("pretrained", True))
    cfg["pretrained"] = pretrained
    extra_ch = extra_channels(feature)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    json.dump({**cfg, "device": str(device), "arch": "swin_unet"}, open(os.path.join(args.out, "config_used.json"), "w"), indent=2)

    train_ds = SliceDataset(cfg["data_root"], cfg["list_dir"], "train", cfg["img_size"], args.limit, feature=feature)
    val_ds = SliceDataset(cfg["data_root"], cfg["list_dir"], "val", cfg["img_size"], args.limit, feature=feature)
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"])

    model = SwinUnet(cfg["num_classes"], extra_ch=extra_ch, pretrained=pretrained).to(device)
    criterion = CSSNetLoss(cfg["num_classes"], cfg["topk_threshold"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["base_lr"], weight_decay=cfg["weight_decay"])
    total_iters = max(cfg["max_epochs"] * max(len(train_dl), 1), 1)
    patience = cfg["early_stop_patience"]
    min_delta = cfg["early_stop_min_delta"]

    log, best_val, stale, it, start_epoch = [], -1.0, 0, 0, 0
    last_path = os.path.join(args.out, "last.pth")
    log_path = os.path.join(args.out, "log.json")
    if args.resume and os.path.isfile(last_path):
        ckpt = _load(last_path, device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch, it, best_val, stale = ckpt["epoch"] + 1, ckpt["it"], ckpt["best_val"], ckpt["stale"]
        if os.path.isfile(log_path):
            log = json.load(open(log_path))
        print(f"resume from epoch {start_epoch}, best val dice {best_val:.4f}")

    for epoch in range(start_epoch, cfg["max_epochs"]):
        model.train()
        t0, losses = time.time(), []
        for batch in tqdm(train_dl, desc=f"epoch {epoch}", leave=False):
            x, y = batch["image"].to(device), batch["label"].to(device)
            extra = batch["extra"].to(device) if "extra" in batch else None
            if cfg["lr_schedule"] == "poly":
                for g in optimizer.param_groups:
                    g["lr"] = cfg["base_lr"] * (1 - it / total_iters) ** 0.9
            logits = model(x, extra)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            it += 1

        val_dice = validate(model, val_dl, cfg["num_classes"], device)
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else 0.0, "val_mean_dice": val_dice, "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0}
        if val_dice > best_val + min_delta:
            best_val = val_dice
            stale = 0
            torch.save(model.state_dict(), os.path.join(args.out, "best.pth"))
            rec["best"] = True
        else:
            stale += 1
            rec["best"] = False
            rec["stale_epochs"] = stale
        log.append(rec)
        print(json.dumps(rec))
        json.dump(log, open(log_path, "w"), indent=1)
        torch.save({"epoch": epoch, "it": it, "best_val": best_val, "stale": stale, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, last_path)
        if stale >= patience:
            print(f"early stop at epoch {epoch}: val mean Dice unchanged for {patience} epochs (best {best_val:.4f})")
            break
    print(f"done. best val mean dice {best_val:.4f}")


@torch.no_grad()
def validate(model, dl, num_classes, device):
    model.eval()
    scores = []
    for batch in dl:
        extra = batch["extra"].to(device) if "extra" in batch else None
        pred = torch.argmax(model(batch["image"].to(device), extra), dim=1).cpu().numpy()
        for p, g in zip(pred, batch["label"].numpy()):
            d, _ = dice_iou(p, g, num_classes)
            if not np.all(np.isnan(d)):
                scores.append(np.nanmean(d))
    return float(np.mean(scores)) if scores else 0.0


def _load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


if __name__ == "__main__":
    main()
