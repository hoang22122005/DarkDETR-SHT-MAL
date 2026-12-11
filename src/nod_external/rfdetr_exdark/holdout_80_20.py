"""An image-group random holdout that consumes no evaluation labels at training time."""
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import zlib

if __package__:
    from .resplit_80_20 import digest, encode
else:
    from resplit_80_20 import digest, encode


def partition(pixels, seed):
    groups = defaultdict(list)
    for origin, rows in pixels.items():
        for row in rows:
            groups[row["sha256"]].append((origin, row["file_name"]))
    count = sum(map(len, groups.values()))
    target = round(count * 0.2)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    result = {"train": [], "test": []}
    for key in keys:
        group = groups[key]
        side = "test" if len(result["test"]) + len(group) <= target else "train"
        result[side].extend(group)
    assert len(result["test"]) == target and len(result["train"]) + target == count
    return result


def pack(document, hashes):
    payload = encode({"document": document, "image_sha256": hashes})
    return base64.b64encode(zlib.compress(payload, level=9)).decode("ascii")


def dataset_root():
    matches = list(Path("/kaggle/input").rglob("train/_annotations.coco.json"))
    assert len(matches) == 1
    return matches[0].parents[1]


def materialize(split, packed, expected, source, destination):
    payload = json.loads(zlib.decompress(base64.b64decode(packed, validate=True)))
    document = payload["document"]
    hashes = payload["image_sha256"]
    content = encode(document)
    assert hashlib.sha256(content).hexdigest() == expected
    folder = destination / split
    folder.mkdir(parents=True, exist_ok=True)
    names = {im["file_name"] for im in document["images"]}
    assert names == hashes.keys()
    for name, sha in hashes.items():
        original = source / name
        assert digest(original) == sha, name
        link = folder / name
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            assert link.resolve() == original.resolve()
        else:
            link.symlink_to(original)
    (folder / "_annotations.coco.json").write_bytes(content)
    return folder
