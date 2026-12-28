"""Lung masks (torchxrayvision ChestX-Det PSPNet, same recipe as tb_cxr_qatar/lung_mask_preprocess.py) for
every standardized corpus. Writes <corpus>_mask.npy (bool, N x S x S, S = TB_RES), <corpus>_lung.npy (uint8,
outside-lung = 0) and <corpus>_mask.json (parameters, coverage, failed rows). Segmentation failures (< --min-area of the
frame) are kept unmasked. --dilate and --close are pixel counts at size S, so scale them with TB_RES."""
import argparse
import hashlib
import json
import os

import numpy as np

from datasets.tb_cxr_qatar.lung_mask_preprocess import refine_mask, segment_lungs
from datasets.tb_multi.standardize import OUT_DIR, load_corpus
from utils.device import get_device


def build_masks(img, device, dilate, close, min_area):
    """uint8 images (N, S, S) -> (bool masks, bool failed). Failed images get an all-True mask."""
    raw = segment_lungs(img.astype(np.float32) / 255.0, device)
    masks = np.stack([refine_mask(m, dilate, close) for m in raw])
    failed = masks.mean(axis=(1, 2)) < min_area
    masks[failed] = True
    return masks, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", nargs="+", default=["qatar", "montgomery", "shenzhen", "tbx11k", "pakistan", "cidrz"])
    ap.add_argument("--dilate", type=int, default=6)
    ap.add_argument("--close", type=int, default=3)
    ap.add_argument("--min-area", type=float, default=0.05)
    args = ap.parse_args()
    device = get_device()
    for c in args.corpora:
        img, _ = load_corpus(c)
        masks, failed = build_masks(img, device, args.dilate, args.close, args.min_area)
        print(f"{c}: n={len(img)} mask area mean {masks[~failed].mean():.3f}, failures {int(failed.sum())}", flush=True)
        np.save(os.path.join(OUT_DIR, f"{c}_mask.npy"), masks)
        np.save(os.path.join(OUT_DIR, f"{c}_lung.npy"), np.where(masks, img, 0).astype(np.uint8))
        with open(os.path.join(OUT_DIR, f"{c}_mask.json"), "w") as f:
            json.dump(dict(size=img.shape[-1], n=len(img), dilate=args.dilate, close=args.close, min_area=args.min_area,
                           failures=int(failed.sum()), failed=np.flatnonzero(failed).tolist(),
                           coverage=float(masks[~failed].mean()),
                           image_sha256=hashlib.sha256(img.tobytes()).hexdigest(),
                           mask_sha256=hashlib.sha256(masks.tobytes()).hexdigest()), f, indent=1)


if __name__ == "__main__":
    main()
