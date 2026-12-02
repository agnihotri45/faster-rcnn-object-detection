"""Faster R-CNN inference on a folder of images (torchvision, COCO-pretrained).

Usage:
  python detect.py --input input_images --output results --threshold 0.5
  python detect.py --input input_images --output results --compare 0.3 0.5 0.8
"""
import argparse, csv, sys
from pathlib import Path

import torch
from torchvision.io import read_image, write_png, ImageReadMode
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights)
from torchvision.utils import draw_bounding_boxes

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model(device, nms_iou, use_pretrained=True):
    # (1) architecture + (2) pretrained weight loading in one call
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if use_pretrained else None
    model = fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=None,
                                    box_score_thresh=0.05)  # keep low; we filter ourselves
    model.roi_heads.nms_thresh = nms_iou   # final per-class NMS threshold
    model.to(device).eval()                # eval mode = inference behaviour
    cats = weights.meta["categories"] if weights else [f"cls{i}" for i in range(91)]
    preprocess = weights.transforms() if weights else (lambda x: x.float() / 255)
    return model, cats, preprocess


@torch.no_grad()
def predict(model, preprocess, img_uint8, device):
    # (3) preprocessing: uint8 [0,255] -> float [0,1]; model resizes/normalises internally
    x = preprocess(img_uint8).to(device)
    # (4) forward pass: backbone -> RPN -> RoI Align -> heads -> NMS
    out = model([x])[0]
    # (5) prediction generation: dict of boxes (x1,y1,x2,y2), labels, scores
    return {k: v.cpu() for k, v in out.items()}


def filter_and_draw(img, out, cats, thr):
    # (7) confidence filtering
    keep = out["scores"] >= thr
    boxes, labels, scores = out["boxes"][keep], out["labels"][keep], out["scores"][keep]
    texts = [f"{cats[l]} {s:.2f}" for l, s in zip(labels.tolist(), scores.tolist())]
    # (9) visualization: boxes + "label score"
    h = img.shape[1]
    drawn = draw_bounding_boxes(img, boxes, texts, colors="lime",
                                width=2,font="arial.ttf", font_size=14) \
        if len(boxes) else img
    return drawn, [(cats[l], round(s, 3)) for l, s in zip(labels.tolist(), scores.tolist())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="input_images")
    ap.add_argument("--output", default="results")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--compare", type=float, nargs="+", help="run several thresholds, e.g. 0.3 0.5 0.8")
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    model, cats, pre = load_model(device, a.nms_iou)
    files = sorted(p for p in Path(a.input).iterdir() if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"No images found in {a.input}")
    thresholds = a.compare or [a.threshold]
    out_dir = Path(a.output); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in files:
        img = read_image(str(f), ImageReadMode.RGB)
        out = predict(model, pre, img, device)
        for thr in thresholds:
            drawn, dets = filter_and_draw(img, out, cats, thr)
            write_png(drawn, str(out_dir / f"{f.stem}_thr{thr:.2f}.png"))
            rows.append([f.name, thr, len(dets), "; ".join(f"{c}:{s}" for c, s in dets)])
            print(f"{f.name:30s} thr={thr:.2f} -> {len(dets)} objects")
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image", "threshold", "num_detections", "detections"]); w.writerows(rows)
    print(f"Saved images and summary.csv to {out_dir}/")


if __name__ == "__main__":
    main()
