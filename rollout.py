"""policy rollouts"""

import json
import pickle
import subprocess
import time
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np

import act
import bc
from tools import data, resnet, robot, stream

# config
CKPT = Path("outputs/act/step_10000.pkl")
EPISODES = 10
SECONDS = 25
EXECUTE_FIRST = 100 # actions from the first policy call (prevent idling)
EXECUTE = 80
STREAM = True # live view on a port
LOG = Path("outputs/rollouts.jsonl")
RUNS = Path("outputs/rollouts")


def batched(obs):
    images = {}
    for c, img in obs["images"].items():
        images[c] = img[None] # (1, 480, 640, 3)
    return {"images": images, "state": obs["state"][None]}


def check_stats(ckpt):
    for name, value in ckpt["stats"].items():
        assert np.allclose(value, getattr(data, name.upper())), name


def bc_policy(ckpt):
    # older image checkpoints predate the use_images flag
    bc.USE_IMAGES = ckpt["config"].get("use_images", True)
    for name, value in ckpt["config"].items():
        assert value == getattr(bc, name.upper()), name

    @jax.jit
    def forward(batch):
        feats, state = bc.features(bc.backbone_vars, batch)
        out = bc.head.apply({"params": ckpt["params"]}, feats, state)
        return out[0]

    def policy(obs):
        return data.unnormalize_action(np.asarray(forward(batched(obs))))

    return policy


def act_policy(ckpt):
    head = act.ACT(**ckpt["config"])
    body, backbone_vars = resnet.load()
    backbone_params = backbone_vars["params"]
    backbone_stats = {"batch_stats": backbone_vars["batch_stats"]}
    if ckpt["finetune_backbone"]:
        backbone_params = ckpt["backbone_params"]
        backbone_stats = ckpt["backbone_stats"]

    @jax.jit
    def forward(batch):
        feats, state = act.extract_features(
            body, backbone_params, backbone_stats, batch
        )
        out, _, _ = cast(
            tuple[Any, Any, Any],
            head.apply({"params": ckpt["params"]}, feats, state, train=False),
        )
        return out[0]

    def policy(obs):
        return data.unnormalize_action(np.asarray(forward(batched(obs))))

    return policy


def save(trace, name):
    """trace.npz (state, target, action) and episode.mp4 (overhead | wrist)"""
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "trace.npz",
        state=np.stack(trace["state"]),
        target=np.stack(trace["target"]),
        action=np.stack(trace["action"]),
    )
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", "1280x480", "-r", str(data.FPS),
           "-i", "-", "-pix_fmt", "yuv420p", str(out / "episode.mp4")]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for o, w in zip(trace["overhead"], trace["wrist"], strict=True):
        proc.stdin.write(np.concatenate([o, w], 1).tobytes())
    proc.stdin.close()
    proc.wait()


def warm_up(policy, obs):
    """time second call"""
    policy(obs)
    start = time.perf_counter()
    policy(obs)
    ms = (time.perf_counter() - start) * 1000
    print(f"policy {ms:.0f} ms per call, budget {1000 / data.FPS:.0f} ms")


def main():
    with open(CKPT, "rb") as f:
        ckpt = pickle.load(f)
    check_stats(ckpt)
    if "keypoints" in ckpt["config"]: # bc (act doesnt have keypoints)
        policy = bc_policy(ckpt)
    else:
        policy = act_policy(ckpt)

    show = stream.Stream().publish if STREAM else None
    arm = robot.connect()
    try:
        obs = robot.observe(arm)
        print("state     ", obs["state"].round(1))
        print("demo start", robot.HOME.round(1))
        warm_up(policy, obs)
        robot.move_to(arm, robot.HOME)
        for _ in range(EPISODES):
            mark = input("mark (C/N/E/S/W), reset the pawn, enter to go: ")
            late, trace = robot.run_episode(
                arm, policy, SECONDS, EXECUTE, EXECUTE_FIRST, show
            )
            save(trace, f"{int(time.time())}_{mark}")
            outcome = input("outcome (success, or a failure label): ")
            with open(LOG, "a") as f:
                f.write(json.dumps({
                    "ckpt": str(CKPT), "mark": mark, "outcome": outcome,
                    "late_ticks": late, "execute": EXECUTE,
                    "execute_first": EXECUTE_FIRST,
                    "time": time.time(),
                }) + "\n")
            robot.move_to(arm, robot.HOME)
    finally:
        robot.disconnect(arm)


if __name__ == "__main__":
    main()
