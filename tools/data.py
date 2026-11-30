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
DATA = Path(__file__).resolve().parents[1] / "data"
DATASETS = [
    {
        "name": "t1a_demos_v1",
        "exclude": [14, 19], # clipped eps
        "marks": "ECNWS WCESN EWNSC SNEWC WCENS NESCW SCEWN WCNES CSENW NWECS",
    },
    {"name": "t1a_demos_v2", "exclude": [], "marks": "CNCECWCSCCNSEWCCCCCC"},
]
FPS = 30
CHUNK = 1 # actions / sample (only used by make_dataset)
CAMERAS = ("overhead", "wrist")
N_VAL_NEW = 3 # last v2 episodes held out
# imagenet mean and std dev for image normalization
IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SETS = [] # datasets that exist on disk
parts: list[pd.DataFrame] = []
MARKS = ""
for spec in DATASETS:
    root = DATA / spec["name"]
    if not root.exists():
        continue
    d = pd.concat(pd.read_parquet(f) for f in sorted(root.glob("data/chunk-*/file-*.parquet")))
    marks = spec["marks"].replace(" ", "")
    assert len(marks) == d.episode_index.nunique(), spec["name"]
    d = d[~d.episode_index.isin(spec["exclude"])]
    SETS.append({
        "name": spec["name"], "root": root, "rows": len(d),
        "episodes": sorted(int(e) for e in d.episode_index.unique()),
        "action": np.stack(d["action"].to_list()),
    })
    parts.append(d.assign(episode_index=d.episode_index + len(MARKS)))
    MARKS += marks
df = pd.concat(parts, ignore_index=True)
EPISODES = sorted(int(e) for e in df.episode_index.unique())
all_state = np.stack(df["observation.state"].to_list())
all_action = np.stack(df["action"].to_list())

assert SETS[0]["name"] == "t1a_demos_v1"
v1 = SETS[0]["rows"]
N_V1 = len(DATASETS[0]["marks"].replace(" ", "")) # episodes in v1, with the excluded ones
STATE_MEAN, STATE_STD = all_state[:v1].mean(0), all_state[:v1].std(0)
ACTION_MEAN, ACTION_STD = all_action[:v1].mean(0), all_action[:v1].std(0)

# we're about to divide by this, so want to make sure its not ~ 0
assert (STATE_STD > 1e-3).all() and (ACTION_STD > 1e-3).all()

# hold out one random v1 ep, to diagnose training
rng = np.random.default_rng(0)
VAL = []
for m in "CNEWS":
    candidates = []
    for e in EPISODES:
        if e < N_V1 and MARKS[e] == m:
            candidates.append(e)
    VAL.append(int(rng.choice(candidates)))
VAL.sort()

# last recorded v2 eps
VAL_NEW = EPISODES[-N_VAL_NEW:] if len(SETS) > 1 else []
TRAIN = [e for e in EPISODES if e not in VAL + VAL_NEW]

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


def make_dataset(spec):
    """one LeRobotDataset, from an entry of SETS"""
    offsets = [] # s ahead of current frame, one per action chunk
    for i in range(CHUNK):
        offsets.append(i / FPS)
    ds = LeRobotDataset(
        "conjeevaram/" + spec["name"],
        root=spec["root"],
        episodes=spec["episodes"],
        return_uint8=True, # uint8 CHW
        delta_timestamps={"action": offsets},
    )
    assert ds.fps == FPS, f"{ds.fps} VS {FPS}"
    assert len(ds) == spec["rows"], "loader and parquet disagree on frames"
    return ds


class Frames:
    """frames[idx] over per-dataset memmaps, as if they were one array"""

    def __init__(self, maps):
        self.maps = maps
        self.starts = np.cumsum([0] + [len(m) for m in maps])

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        which = np.searchsorted(self.starts, idx, side="right") - 1
        if idx.ndim == 0:
            return self.maps[which][idx - self.starts[which]]
        out = np.empty((len(idx), *self.maps[0].shape[1:]), dtype=np.uint8)
        for k, m in enumerate(self.maps):
            here = which == k
            out[here] = m[idx[here] - self.starts[k]]
        return out


def load_frames():
    """memmapped uint8 frames per camera, rows in df order"""
    frames = {}
    for c in CAMERAS:
        maps = [np.load(s["root"] / f"frames_{c}.npy", mmap_mode="r") for s in SETS]
        frames[c] = Frames(maps)
        assert frames[c].starts[-1] == len(df)
    return frames


def get_batch(frames, idx, chunk):
    """rows idx of df -> numpy batch. images and state are raw: run
    preprocess() on them (on the gpu, inside the jitted step)"""
    idx = np.sort(idx) # sorted reads are faster from disk
    images = {}
    for c in CAMERAS:
        images[c] = frames[c][idx]
    ahead = idx[:, None] + np.arange(chunk)
    end = last[idx][:, None]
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
    for spec in SETS:
        print(
            f"{spec['name']}: {len(spec['episodes'])} episodes, {spec['rows']:,} frames "
            f"({spec['rows'] / FPS / 60:.1f} min)"
        )
    print(f"TRAIN {len(TRAIN)}  VAL {len(VAL)}  VAL_NEW {len(VAL_NEW)}")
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
