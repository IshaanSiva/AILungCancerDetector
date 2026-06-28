"""
Run inference on a single histopathology image.

Usage:
    python src/predict.py --image path/to/image.jpg
    python src/predict.py --image path/to/image.jpg --checkpoint outputs/checkpoints/best_model.pth
"""

import argparse
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.dataset import CLASS_LABELS, CLASS_NAMES, EVAL_TRANSFORMS
from src.model import build_model, load_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image",      required=True,                                type=str)
    p.add_argument("--checkpoint", default="outputs/checkpoints/best_model.pth", type=str)
    p.add_argument("--threshold",  default=0.5,                                  type=float)
    return p.parse_args()


def predict(image_path, model, device, class_names):
    img    = Image.open(image_path).convert("RGB")
    tensor = EVAL_TRANSFORMS(img).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    results = sorted(
        [{"class": class_names[i], "label": CLASS_LABELS.get(class_names[i], class_names[i]), "prob": probs[i].item()}
         for i in range(len(class_names))],
        key=lambda x: x["prob"], reverse=True
    )
    return results


def main():
    args = parse_args()
    if not os.path.isfile(args.image):
        print(f"Image not found: {args.image}"); sys.exit(1)
    if not os.path.isfile(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}\nTrain first: python src/train.py"); sys.exit(1)

    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )

    model = build_model(num_classes=len(CLASS_NAMES)).to(device)
    epoch, _ = load_checkpoint(model, args.checkpoint, device=device)

    results = predict(args.image, model, device, CLASS_NAMES)

    print(f"\nImage:      {args.image}")
    print(f"Checkpoint: epoch {epoch}\n")
    print("Probabilities:")
    print("-" * 52)
    for r in results:
        bar = "#" * int(r["prob"] * 30)
        print(f"  {r['label']:40s} {r['prob']*100:5.1f}%  {bar}")
    print("-" * 52)

    top = results[0]
    if top["prob"] >= args.threshold:
        print(f"\nPrediction : {top['label']}")
        print(f"Confidence : {top['prob']*100:.1f}%")
    else:
        print(f"\nLow confidence ({top['prob']*100:.1f}% < threshold {args.threshold*100:.0f}%) — result inconclusive")

    aca = next((r for r in results if r["class"] == "lung_aca"), None)
    if aca:
        risk = "HIGH" if aca["prob"] >= 0.5 else ("MODERATE" if aca["prob"] >= 0.3 else "LOW")
        print(f"Adenocarcinoma risk: {risk} ({aca['prob']*100:.1f}%)")


if __name__ == "__main__":
    main()
