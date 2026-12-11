"""Run the manuscript's fixed ExDark and NOD protocols."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def config(family, variant):
    path = ROOT / "configs" / family / f"{variant}.json"
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check_annotation(dataset, split, cfg, check_images=True):
    directory = dataset / split
    annotation = directory / "_annotations.coco.json"
    if sha256(annotation) != cfg["annotation_sha256"][split]:
        raise ValueError(f"Unexpected annotation SHA-256 for {split}: {annotation}")
    images = json.loads(annotation.read_bytes())["images"]
    if len(images) != cfg["counts"][split]:
        raise ValueError(f"Unexpected image count in {split}")
    if check_images:
        for image in images:
            path = directory / image["file_name"]
            if not path.is_file():
                raise FileNotFoundError(path)
    return annotation


def select_nod_variant(cfg, variant, final):
    if variant is None:
        return cfg
    name = {"baseline": "m0", "sht": "sht", "sht-mal": final}[variant]
    return {**cfg, "candidates": [name], "sources": [source for source in cfg["sources"] if source["name"] == name]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    variants = ("baseline", "sht", "sht-mal")
    train = commands.add_parser("exdark-train")
    train.add_argument("variant", choices=variants)
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--weights", type=Path, required=True)
    test = commands.add_parser("exdark-test")
    test.add_argument("variant", choices=variants)
    test.add_argument("--dataset", type=Path, required=True)
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--fp32", action="store_true", help="Use full precision on GPUs with mixed-precision overflows.")
    inspect = commands.add_parser("verify-exdark")
    inspect.add_argument("--dataset", type=Path, required=True)
    inspect.add_argument("split", nargs="+", choices=("train", "valid", "test"))
    nod_train = commands.add_parser("nod-train")
    nod_train.add_argument("variant", choices=variants)
    nod_zero = commands.add_parser("nod-zero-shot")
    nod_supervised = commands.add_parser("nod-supervised-test")
    for command in (nod_zero, nod_supervised):
        command.add_argument("--dataset", type=Path, help="Prepared NOD Test root. Defaults to the Kaggle input layout.")
        command.add_argument("--output", type=Path, default=Path("/kaggle/working"), help="Parent directory for results.")
        command.add_argument("--fp32", action="store_true", help="Use full precision on GPUs with mixed-precision overflows.")
        command.add_argument("--variant", choices=variants, help="Evaluate one configuration. Defaults to all three.")
    nod_supervised.add_argument("--checkpoints", type=Path, help="Directory with the three downloaded NOD checkpoints.")
    args = parser.parse_args()

    if args.command == "verify-exdark":
        cfg = config("exdark_eval", "test")
        for split in args.split:
            print(f"Verified {check_annotation(args.dataset, split, cfg)}")
        return

    if args.command == "exdark-train":
        dataset = args.dataset.resolve()
        if (dataset / "test").exists():
            parser.error("Use a training root with train/ and valid/ only.")
        cfg = config("exdark_train", args.variant)
        for split in ("train", "valid"):
            check_annotation(dataset, split, cfg)
        sys.path.insert(0, str(ROOT / "src/exdark_train"))
        from rfdetr_exdark.atomic_relaunch import AUTHOR_SHA256
        from rfdetr_exdark.preflight_auditor import audit_model_integrity_and_convergence
        from rfdetr_exdark.resplit_training import run

        weights = args.weights.resolve()
        if sha256(weights) != AUTHOR_SHA256:
            parser.error("The supplied file does not match the manuscript COCO checkpoint.")
        run(cfg, audit_model_integrity_and_convergence, input_resolver=lambda: (dataset, weights))
    elif args.command == "exdark-test":
        import torch
        from pycocotools.coco import COCO

        cfg = config("exdark_eval", "test")
        dataset = args.dataset.resolve()
        annotation = check_annotation(dataset, "test", cfg)
        check_annotation(dataset, "train", cfg, check_images=False)
        checkpoint = args.checkpoint.resolve()
        if sha256(checkpoint) != cfg["checkpoints"][args.variant]:
            parser.error("The checkpoint does not match the archived paper result.")
        sys.path.insert(0, str(ROOT / "src/exdark_eval"))
        from rfdetr_exdark.resplit_evaluation import evaluate

        expected = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        args.output.mkdir(parents=True, exist_ok=True)
        result = evaluate(checkpoint, expected, dataset, "test", COCO(str(annotation)),
                          args.output / "predictions.json", fp32=args.fp32)
        result["eval_precision"] = "fp32" if args.fp32 else "upstream-default"
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif args.command == "nod-train":
        sys.path.insert(0, str(ROOT / "src/nod"))
        from rfdetr_exdark.nod_train_runner import run

        run(config("nod", args.variant))
    elif args.command == "nod-zero-shot":
        sys.path.insert(0, str(ROOT / "src/nod_external"))
        from rfdetr_exdark.nod_external_rgb_eval import run

        cfg = select_nod_variant(config("nod_external", "zero-shot"), args.variant, final="mal")
        run(cfg, dataset=args.dataset, output=args.output, fp32=args.fp32)
    else:
        sys.path.insert(0, str(ROOT / "src/nod_supervised"))
        from rfdetr_exdark.nod_trained_test_eval import run

        cfg = select_nod_variant(config("nod_supervised", "test"), args.variant, final="mal_sht")
        run(cfg, dataset=args.dataset, checkpoints=args.checkpoints, output=args.output, fp32=args.fp32)


if __name__ == "__main__":
    main()
