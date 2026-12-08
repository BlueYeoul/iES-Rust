"""Verified IDX input. Set IES_DATA to reuse a local cache."""

import gzip
import hashlib
import os
import struct
import urllib.request
from pathlib import Path

from ies_rust import Images

URLS = {
    "mnist": "https://storage.googleapis.com/cvdf-datasets/mnist",
    "fashion": "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion",
}
ROOT = Path(os.environ.get("IES_DATA", "data"))
DIGESTS = {
    name: digest
    for digest, name in (
        line.split()
        for line in Path(__file__).with_name("gray.sha256").read_text().splitlines()
    )
}


def idx(dataset, name, n, images):
    file = f"{name}-images-idx3-ubyte.gz" if images else f"{name}-labels-idx1-ubyte.gz"
    path = ROOT / dataset / file
    if path.exists():
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(f"{URLS[dataset]}/{file}", timeout=90) as source:
            payload = source.read()
    if hashlib.sha256(payload).hexdigest() != DIGESTS[f"data/{dataset}/{file}"]:
        raise ValueError(f"checksum mismatch for {path}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(payload)
    raw = gzip.decompress(payload)
    header = (
        struct.pack(">IIII", 2051, n, 28, 28) if images else struct.pack(">II", 2049, n)
    )
    if not raw.startswith(header) or len(raw) != len(header) + n * (
        784 if images else 1
    ):
        raise ValueError("unexpected IDX layout")
    return raw[len(header) :]


def load(dataset, factory=Images):
    x = idx(dataset, "train", 60000, True)
    y = idx(dataset, "train", 60000, False)
    t = idx(dataset, "t10k", 10000, True)
    u = idx(dataset, "t10k", 10000, False)
    return (
        factory(x[: 55000 * 784], y[:55000]),
        factory(x[55000 * 784 :], y[55000:]),
        factory(t, u),
    )
