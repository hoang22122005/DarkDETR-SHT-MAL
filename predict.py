"""Run one RGB image through a released ExDark or NOD checkpoint."""

import argparse
import json
from pathlib import Path

from reproduce import config, sha256


EXDARK_CLASSES = (
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair", "Cup", "Dog",
    "Motorbike", "People", "Table",
)
NOD_CLASSES = ("person", "bicycle", "car")
VARIANTS = ("baseline", "sht", "sht-mal")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("exdark", "nod"))
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", help="Use cpu for a CPU-only machine.")
    parser.add_argument("--threshold", type=float, default=0.28)
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1].")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint file not found: {args.checkpoint}")
    if not args.image.is_file():
        parser.error(f"Image file not found: {args.image}")

    if args.dataset == "exdark":
        names = EXDARK_CLASSES
        expected = config("exdark_eval", "test")["checkpoints"][args.variant]
    else:
        names = NOD_CLASSES
        source_id = dict(zip(VARIANTS, ("m0", "sht", "mal_sht"), strict=True))[args.variant]
        sources = config("nod_supervised", "test")["sources"]
        expected = next(source["sha256"] for source in sources if source["name"] == source_id)
    checkpoint = args.checkpoint.resolve()
    if sha256(checkpoint) != expected:
        parser.error("The checkpoint SHA-256 does not match the chosen dataset and variant.")

    from PIL import Image
    from rfdetr import RFDETRLarge

    detector = RFDETRLarge(
        device=args.device, resolution=704, num_classes=len(names),
        pretrain_weights=str(checkpoint), compile=False, cuda_graphs=False,
    )
    with Image.open(args.image) as image:
        detections = detector.predict(image.convert("RGB"), threshold=args.threshold)

    predictions = []
    for box, score, label in zip(detections.xyxy, detections.confidence, detections.class_id, strict=True):
        label = int(label)
        if 0 <= label < len(names) and box[2] > box[0] and box[3] > box[1]:
            predictions.append({
                "category_id": label + 1,
                "category": names[label],
                "score": float(score),
                "xyxy": box.tolist(),
            })
    print(json.dumps(predictions, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
