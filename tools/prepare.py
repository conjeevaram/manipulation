"""
decode the demo videos once into uint8 arrays on disk, so training reads
random frames from a memmap instead of seeking into AV1 video
it was super slow before.
"""

import sys

import numpy as np
from torch.utils.data import DataLoader

from tools import data

H, W = 480, 640
B = 64


def path(spec, camera):
    return spec["root"] / f"frames_{camera}.npy"


def collate(items):
    out = {}
    for c in data.CAMERAS:
        arrays = []
        for x in items:
            chw = x[f"observation.images.{c}"].numpy()
            arrays.append(chw.transpose(1, 2, 0))
        out[c] = np.stack(arrays)
    return out


if __name__ == "__main__":
    names = [s["name"] for s in data.SETS]
    if len(sys.argv) != 2 or sys.argv[1] not in names:
        sys.exit(f"usage: python -m tools.prepare <dataset>  (one of {names})")
    spec = data.SETS[names.index(sys.argv[1])]
    ds = data.make_dataset(spec)
    N = len(ds)
    out = {}
    for c in data.CAMERAS:
        out[c] = np.lib.format.open_memmap(
            path(spec, c), mode="w+", dtype=np.uint8, shape=(N, H, W, 3)
        )
    loader = DataLoader(
        ds,
        batch_size=B,
        shuffle=False, # rows must stay in dataset order
        collate_fn=collate,
        num_workers=4,
        multiprocessing_context="spawn",
    )
    i = 0
    for batch in loader:
        n = len(batch["overhead"])
        for c in data.CAMERAS:
            out[c][i:i + n] = batch[c]
        i += n
        print(f"\r{i}/{N}", end="", flush=True)
    assert i == N
    for c in data.CAMERAS:
        out[c].flush()

    # spot check against a fresh decode, and that row order matches this dataset's rows
    for i in np.random.default_rng(0).integers(0, N, 20):
        item = ds[int(i)]
        assert np.allclose(item["action"][0].numpy(), spec["action"][i])
        for c in data.CAMERAS:
            frames = np.load(path(spec, c), mmap_mode="r")
            chw = item[f"observation.images.{c}"].numpy()
            assert (frames[i] == chw.transpose(1, 2, 0)).all(), (c, i)
    print("\nverified")
