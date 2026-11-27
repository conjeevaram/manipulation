"""
this tool will provide the data for all policy training in
(obs, next chunk actions) pairs.

the only difference in service between policies will be the size of the chunk
(eg 1 for BC, vs 100 for ACT)

we can use this both for training, and inference!
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader

# config
ROOT = Path(__file__).resolve().parents[1] / "data/t1a_demos_v1"
REPO_ID = "conjeevaram/t1a_demos_v1"
EXCLUDE = [14, 19]  # these episodes were clipped by the 25s limit
FPS = 30
CHUNK = 1  # actions / sample (depending on the policy architecture)
CAMERAS = ("overhead", "wrist")
# imagenet  mean and std dev for image normalization
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

df = pd.read_parquet(ROOT / "data/chunk-000/file-000.parquet")
EPISODES = []
for e in sorted(df.episode_index.unique()):
    if e not in EXCLUDE:
        EPISODES.append(int(e))
df = df[df.episode_index.isin(EPISODES)]
all_state = np.stack(df["observation.state"].to_list())  # (N, 6)
all_action = np.stack(df["action"].to_list())  # (N, 6)
STATE_MEAN, STATE_STD = all_state.mean(0), all_state.std(0)
ACTION_MEAN, ACTION_STD = all_action.mean(0), all_action.std(0)

# we're about to divide by this, so want to make sure its not ~ 0
assert (STATE_STD > 1e-3).all() and (ACTION_STD > 1e-3).all()


def preprocess(images, state):
    """return float 32 normalized copies of images and state"""
    out = {}
    for c in CAMERAS:
        out[c] = (images[c].astype(np.float32) / 255 - IMG_MEAN) / IMG_STD
    state = ((state - STATE_MEAN) / STATE_STD).astype(np.float32)
    return out, state


def normalize_action(a):
    return ((a - ACTION_MEAN) / ACTION_STD).astype(np.float32)


def unnormalize_action(a):
    return a * ACTION_STD + ACTION_MEAN


def make_dataset():
    offsets = []  # s ahead of current frame, one per action chunk
    for i in range(CHUNK):
        offsets.append(i / FPS)
    ds = LeRobotDataset(
        REPO_ID,
        root=ROOT,
        episodes=EPISODES,
        return_uint8=True,  # uint8 CHW
        delta_timestamps={"action": offsets},
    )
    assert ds.fps == FPS, f"{ds.fps} VS {FPS}"
    assert len(ds) == len(df), "loader and parquet disagree on frame count"
    return ds


def collate(items):
    """lerobotdataset items -> numpy batch"""

    def stack(key):
        arrays = []
        for x in items:
            arrays.append(x[key].numpy())
        return np.stack(arrays)

    images = {}
    for c in CAMERAS:
        chw = stack(f"observation.images.{c}")  # (B, 3, H, W)
        images[c] = chw.transpose(0, 2, 3, 1)  # (B, H, W, 3)
    images, state = preprocess(images, stack("observation.state"))
    return {
        "images": images,
        "state": state,  # (B, 6)
        "action": normalize_action(stack("action")),  # (B, CHUNK, 6)
        "is_pad": stack("action_is_pad"),  # (B, CHUNK) only true past ep's end
    }


def make_loader(ds, batch_size, seed):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,  # a partial batch would recompile with jit
        collate_fn=collate,
        num_workers=4,
        persistent_workers=True,
        multiprocessing_context="spawn",  # forking after jax starts is unsafe
        generator=torch.Generator().manual_seed(seed),
    )


if __name__ == "__main__":
    ds = make_dataset()
    print(
        f"{len(EPISODES)} episodes, {len(ds):,} frames "
        f"({len(ds) / FPS / 60:.1f} min), excluded {EXCLUDE}"
    )
    print(f"state  mean {STATE_MEAN.round(1)}  std {STATE_STD.round(1)}")
    print(f"action mean {ACTION_MEAN.round(1)}  std {ACTION_STD.round(1)}")
    B = 4
    b = next(iter(make_loader(ds, B, seed=0)))
    assert b["state"].shape == (B, 6)
    assert b["action"].shape == (B, CHUNK, 6)
    for c in CAMERAS:
        assert b["images"][c].shape == (B, 480, 640, 3), b["images"][c].shape
    print("batch ok")
