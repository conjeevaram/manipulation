"""
this tool will provide the data for all policy training in
(obs, next chunk actions) pairs.

the only difference in service between policies will be the size of the chunk
(eg 1 for BC, vs 100 for ACT)

training reads frames decoded once by tools.prepare (uint8 memmaps), not video.
we can use this both for training, and inference!
"""

from pathlib import Path

import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset

# config
ROOT = Path(__file__).resolve().parents[1] / "data/t1a_demos_v1"
REPO_ID = "conjeevaram/t1a_demos_v1"
EXCLUDE = [14, 19]  # these episodes were clipped by the 25s limit
FPS = 30
CHUNK = 1  # actions / sample (only used by make_dataset)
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

MARKS = "ECNWS WCESN EWNSC SNEWC WCENS NESCW SCEWN WCNES CSENW NWECS"
MARKS = MARKS.replace(" ", "")

# hold out one random episode per mark, to diagnose training
rng = np.random.default_rng(0)
VAL = []
for m in "CNEWS":
    candidates = []
    for e in EPISODES:
        if MARKS[e] == m:
            candidates.append(e)
    VAL.append(int(rng.choice(candidates)))
VAL.sort()
TRAIN = []
for e in EPISODES:
    if e not in VAL:
        TRAIN.append(e)

# row index of the last frame of each row's episode, to pad chunks
ep = df.episode_index.to_numpy()
assert (np.diff(ep) >= 0).all()
last = np.zeros(len(df), dtype=int)
for e in EPISODES:
    rows = np.nonzero(ep == e)[0]
    last[rows] = rows[-1]


def preprocess(images, state):
    """return float 32 normalized copies of images and state.
    works on numpy (live frames) and jax arrays (inside the jitted step)"""
    out = {}
    for c in CAMERAS:
        out[c] = (images[c].astype(np.float32) / 255 - IMG_MEAN) / IMG_STD
    state = ((state - STATE_MEAN) / STATE_STD).astype(np.float32)
    return out, state


def normalize_action(a):
    return ((a - ACTION_MEAN) / ACTION_STD).astype(np.float32)


def unnormalize_action(a):
    return a * ACTION_STD + ACTION_MEAN


def make_dataset(episodes=EPISODES):
    offsets = [] # s ahead of current frame, one per action chunk
    for i in range(CHUNK):
        offsets.append(i / FPS)
    ds = LeRobotDataset(
        REPO_ID,
        root=ROOT,
        episodes=episodes,
        return_uint8=True, # uint8 CHW
        delta_timestamps={"action": offsets},
    )
    assert ds.fps == FPS, f"{ds.fps} VS {FPS}"
    n_frames = int(df.episode_index.isin(episodes).sum())
    assert len(ds) == n_frames, "loader and parquet disagree on frames"
    return ds


def load_frames():
    """memmapped uint8 frames per camera, rows in df order"""
    frames = {}
    for c in CAMERAS:
        frames[c] = np.load(ROOT / f"frames_{c}.npy", mmap_mode="r")
    return frames


def get_batch(frames, idx, chunk):
    """rows idx of df -> numpy batch. images and state are raw: run
    preprocess() on them (on the gpu, inside the jitted step)"""
    idx = np.sort(idx) # sorted reads are faster from disk
    images = {}
    for c in CAMERAS:
        images[c] = frames[c][idx] # (B, H, W, 3) uint8
    ahead = idx[:, None] + np.arange(chunk)  # (B, chunk) row indices
    end = last[idx][:, None]  # (B, 1)
    return {
        "images": images,
        "state": all_state[idx], # (B, 6)
        "action": normalize_action(all_action[np.minimum(ahead, end)]),
        "is_pad": ahead > end, # only true past ep's end
    }


def batches(batch_size, chunk, seed, episodes=EPISODES):
    """endless batches, reshuffled every epoch, partial batch dropped"""
    frames = load_frames()
    rows = np.nonzero(df.episode_index.isin(episodes).to_numpy())[0]
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(rows)
        for i in range(0, len(order) - batch_size + 1, batch_size):
            yield get_batch(frames, order[i : i + batch_size], chunk)


if __name__ == "__main__":
    print(
        f"{len(EPISODES)} episodes, {len(df):,} frames "
        f"({len(df) / FPS / 60:.1f} min), excluded {EXCLUDE}"
    )
    print(f"state  mean {STATE_MEAN.round(1)}  std {STATE_STD.round(1)}")
    print(f"action mean {ACTION_MEAN.round(1)}  std {ACTION_STD.round(1)}")
    B, K = 4, 3
    b = next(batches(B, K, seed=0))
    assert b["state"].shape == (B, 6)
    assert b["action"].shape == (B, K, 6)
    for c in CAMERAS:
        assert b["images"][c].shape == (B, 480, 640, 3), b["images"][c].shape
        assert b["images"][c].dtype == np.uint8
    print("batch ok")