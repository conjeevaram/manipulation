"""follower: read observations, send actions, and run some policy at 30 hz"""

import time
from pathlib import Path

import numpy as np
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower

from tools import data

PORT = "/dev/ttyACM1"
ROBOT_ID = "follower"
CAMERA_PATHS = {
    "overhead": "/dev/v4l/by-path/pci-0000:80:14.0-usb-0:10.3:1.0-video-index0",
    "wrist": "/dev/v4l/by-path/pci-0000:80:14.0-usb-0:10.2:1.0-video-index0",
}
JOINTS = (
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
)
# max any joint can lead the current state per tick, in joint units
# (order: pan, lift, elbow, wrist flex, wrist roll, gripper)
MAX_STEP = np.array([3.0, 8.0, 8.0, 4.0, 3.0, 5.0])
MARGIN = 5.0 # slack past joint range from demo data
HOME_SECONDS = 3.0

LOW = data.all_action.min(0) - MARGIN
HIGH = data.all_action.max(0) + MARGIN
first = np.nonzero(np.diff(data.ep, prepend=-1))[0]
HOME = data.all_state[first].mean(0)


def connect():
    cameras = {}
    for name, path in CAMERA_PATHS.items():
        cameras[name] = OpenCVCameraConfig(
            index_or_path=Path(path), fps=data.FPS, width=640, height=480,
            fourcc="MJPG",
        )
    config = SO101FollowerConfig(port=PORT, id=ROBOT_ID, cameras=cameras)
    robot = SOFollower(config)
    robot.connect(calibrate=False)
    return robot


def observe(robot):
    raw = robot.get_observation()
    state = np.zeros(6, dtype=np.float32)
    for i, joint in enumerate(JOINTS):
        state[i] = raw[f"{joint}.pos"]
    images = {}
    for c in data.CAMERAS:
        images[c] = raw[c] # rgb by default
        assert images[c].shape == (480, 640, 3), images[c].shape
    return {"images": images, "state": state}


def send(robot, action):
    command = {}
    for joint, value in zip(JOINTS, action, strict=True):
        command[f"{joint}.pos"] = float(value)
    robot.send_action(command)


def safe(action, state):
    """never ask for a big jump, or an unrepresented pose (not seen in demos)"""
    action = np.clip(action, state - MAX_STEP, state + MAX_STEP)
    return np.clip(action, LOW, HIGH)


def move_to(robot, target, seconds=HOME_SECONDS):
    """straight line"""
    start = observe(robot)["state"]
    n = int(seconds * data.FPS)
    for i in range(1, n + 1):
        send(robot, start + (target - start) * i / n)
        time.sleep(1 / data.FPS)


def run_episode(robot, policy, seconds, execute, first_execute, show=None):
    """closed loop that calls the policy every `execute` ticks
    (`first_execute` for the first call, since demos start idle).
    `show(images)` is called every tick if given (livestream).
    returns (late tick count, trace of frames, states, targets, actions sent)"""
    queue = []
    late = 0
    n = first_execute
    trace = {"overhead": [], "wrist": [], "state": [], "target": [], "action": []}
    for _ in range(int(seconds * data.FPS)):
        tick = time.perf_counter()
        obs = observe(robot)
        if show:
            show(obs["images"])
        if not queue:
            queue = list(policy(obs)[:n])
            n = execute
        target = queue.pop(0)
        action = safe(target, obs["state"])
        send(robot, action)
        for c in data.CAMERAS:
            trace[c].append(obs["images"][c])
        trace["state"].append(obs["state"])
        trace["target"].append(target)
        trace["action"].append(action)
        spare = 1 / data.FPS - (time.perf_counter() - tick)
        if spare > 0:
            time.sleep(spare)
        else:
            late += 1
    return late, trace


def disconnect(robot):
    """home, then torque off"""
    try:
        move_to(robot, HOME)
    finally:
        robot.disconnect()
