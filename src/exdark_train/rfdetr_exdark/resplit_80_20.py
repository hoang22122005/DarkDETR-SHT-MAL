"""Freeze and materialize a group-random development split."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

TEST_SHA = "36fb2965e6f69cf02d9c68db7d8c60f78b65ee456505eb0ab48ed33130a23846"
EXCLUDED = {"2015_06550.jpg", "2015_04079.jpg", "2015_04082.jpg", "2015_04798.png", "2015_07203.jpg"}
MODES = ("m0", "m1", "mal", "o2m", "dfm")
RECIPE = {mode: 0.25 for mode in MODES[1:]}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def build_partition(pixels, seed):
    test_hashes = {r["sha256"] for r in pixels["test"]}
    groups = defaultdict(list)
    excluded = set()
    for split in ("train", "valid"):
        for row in pixels[split]:
            name, sha = row["file_name"], row["sha256"]
            if split == "valid" and name in EXCLUDED:
                excluded.add(name)
                continue
            if sha in test_hashes:
                raise ValueError(f"Development image duplicates official Test: {split}/{name}")
            groups[sha].append((split, name))
    assert excluded == EXCLUDED
    target = sum(map(len, groups.values())) // 5
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    partitions = {"train": [], "valid": []}
    for sha in order:
        group = groups[sha]
        split = "valid" if len(partitions["valid"]) + len(group) <= target else "train"
        partitions[split].extend(group)
    assert [len(partitions[s]) for s in partitions] == [3836, 959]
    return partitions


def annotations(root, partition):
    originals = {
        split: json.loads((root / split / "_annotations.coco.json").read_bytes())
        for split in sorted({origin for rows in partition.values() for origin, _ in rows})
    }
    categories = originals["train"]["categories"]
    foreground = [c for c in categories if c["id"] in range(1, 13)]
    for document in originals.values():
        assert {c["id"]: c["name"].lower() for c in foreground} == {
            c["id"]: c["name"].lower() for c in document["categories"] if c["id"] in range(1, 13)
        }
    images = {}
    boxes = defaultdict(list)
    for split, document in originals.items():
        images.update({(split, im["file_name"]): im for im in document["images"]})
        for box in document["annotations"]:
            assert box["category_id"] in range(1, 13)
            boxes[split, box["image_id"]].append(box)
    result = {}
    for split, rows in partition.items():
        selected_images, selected_boxes = [], []
        for image_id, (origin, filename) in enumerate(rows, 1):
            source = images[origin, filename]
            selected_images.append({**source, "id": image_id, "file_name": f"{origin}/{filename}"})
            for box in boxes[origin, source["id"]]:
                selected_boxes.append({**box, "id": len(selected_boxes) + 1, "image_id": image_id})
        assert {b["category_id"] for b in selected_boxes} == set(range(1, 13))
        result[split] = {"images": selected_images, "annotations": selected_boxes, "categories": categories}
    return result


def materialize(root, destination, spec):
    partitions = build_partition(spec["pixels"], spec["seed"])
    documents = annotations(root, partitions)
    for split, rows in spec["pixels"].items():
        for row in rows:
            image = root / split / row["file_name"]
            if digest(image) != row["sha256"]:
                raise ValueError(f"Image SHA mismatch: {image}")
    for split, document in documents.items():
        content = encode(document)
        assert hashlib.sha256(content).hexdigest() == spec["annotation_sha256"][split]
        folder = destination / split
        folder.mkdir(parents=True, exist_ok=True)
        for image in document["images"]:
            source = root / image["file_name"]
            link = folder / image["file_name"]
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink():
                assert link.resolve() == source.resolve()
            else:
                link.symlink_to(source)
        (folder / "_annotations.coco.json").write_bytes(content)
    return documents
