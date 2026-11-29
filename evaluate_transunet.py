"""Evaluate a Part 2 TransUNet run on the 12 test volumes.

    python evaluate_transunet.py --config configs/config_part2.yaml --feature none --run runs/part2/transunet
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.common import load_config
from src.dataset import ORGANS, VolumeDataset, resize_image, resize_label
from src.metrics import dice_iou
from src.p2_transunet import TransUNetHybrid, FEATURES


@torch.no_grad()
def predict_volume_hc(model, volume, img_size, device, fn):
    model.eval()
    pred = np.zeros(volume.shape, dtype=np.int64)
    for i, s in enumerate(volume):
        s384 = resize_image(s, img_size)
        x = torch.from_numpy(s384)[None, None].to(device)
        hc = torch.from_numpy(fn(s384))[None].to(device) if fn is not None else None
        out = torch.argmax(model(x, hc), dim=1)[0].cpu().numpy()
        pred[i] = resize_label(out, s.shape[0])
    return pred


def save_overlay(image, gt, pred, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, title, mask in zip(axes, ["image", "ground truth", "prediction"], [None, gt, pred]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        if mask is not None:
            ax.imshow(np.ma.masked_where(mask == 0, mask), cmap="tab10", vmin=0, vmax=9, alpha=0.5, interpolation="nearest")
        ax.set_title(title); ax.axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config_part2.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--feature", default="none", choices=list(FEATURES))
    ap.add_argument("--weights", default="weights/R50+ViT-B_16.npz")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data_root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.data_root: cfg["data_root"] = args.data_root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransUNetHybrid(args.feature, cfg["num_classes"], cfg["img_size"], args.weights).to(device)
    ckpt = torch.load(os.path.join(args.run, "best.pth"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    fn = FEATURES[args.feature][0]

    ds = VolumeDataset(cfg["data_root"], cfg["list_dir"], args.limit)
    overlay_slices = {c: i for c, i in cfg["overlay_slices"]}
    os.makedirs(os.path.join(args.run, "overlays"), exist_ok=True)
    per_case, all_dice, all_iou = {}, [], []
    for sample in tqdm(ds, desc="test volumes"):
        pred = predict_volume_hc(model, sample["image"], cfg["img_size"], device, fn)
        d, j = dice_iou(pred, sample["label"], cfg["num_classes"])
        per_case[sample["case"]] = {"dice": d.tolist(), "iou": j.tolist()}
        all_dice.append(d); all_iou.append(j)
        if sample["case"] in overlay_slices:
            k = overlay_slices[sample["case"]]
            save_overlay(sample["image"][k], sample["label"][k], pred[k],
                         os.path.join(args.run, "overlays", f"{sample['case']}_slice{k:03d}.png"))

    md, mi = np.nanmean(all_dice, axis=0), np.nanmean(all_iou, axis=0)
    res = {"feature": args.feature, "n_cases": len(ds),
           "per_organ": {o: {"dice": float(md[i]), "iou": float(mi[i])} for i, o in enumerate(ORGANS)},
           "mean_dice": float(md.mean()), "mean_iou": float(mi.mean()), "per_case": per_case}
    json.dump(res, open(os.path.join(args.run, "results.json"), "w"), indent=1)
    print(f"{'organ':14s} {'Dice':>8s} {'IoU':>8s}")
    for o in ORGANS:
        print(f"{o:14s} {res['per_organ'][o]['dice']:8.4f} {res['per_organ'][o]['iou']:8.4f}")
    print(f"{'MEAN':14s} {res['mean_dice']:8.4f} {res['mean_iou']:8.4f}")


if __name__ == "__main__":
    main()
