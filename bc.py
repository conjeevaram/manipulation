"""vanilla bc training"""

import pickle
import time
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from tools import data, resnet

# config
CHUNK = 1
BATCH = 32
STEPS = 3000
LR = 1e-4
KEYPOINTS = 32 # softmax keypoints per camera
HIDDEN = 512
LOG_EVERY = 50
EVAL_EVERY = 250
N_EVAL = 10 # held out batches
OVERFIT = False
USE_IMAGES = False # false is a state only ablation
SEED = 0
OUT = Path("outputs/bc" if USE_IMAGES else "outputs/bc_state_only")


def soft_argmax(logits):
    """one image: (H, W, K) logits -> (2 * K,) expected (x, y) per keypoint"""
    H, W, K = logits.shape
    attn = jax.nn.softmax(logits.reshape(H * W, K), axis=0)
    ys, xs = jnp.meshgrid(
        jnp.linspace(-1, 1, H), jnp.linspace(-1, 1, W), indexing="ij"
    )
    pos = jnp.stack([xs.ravel(), ys.ravel()], axis=-1) # (H*W, 2)
    return (attn.T @ pos).ravel() # (K, 2) -> (2K,)

class SpatialSoftmax(nn.Module):
    """(B, H, W, C) feature map -> (B, 2 * keypoints) expected positions"""

    keypoints: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(self.keypoints, (1, 1))(x) # already batch native
        return jax.vmap(soft_argmax)(x)

class BC(nn.Module):
    @nn.compact
    def __call__(self, feats, state):
        """features: camera -> (B, h, w, 512); state: (B, 6)"""
        parts = [state]
        if USE_IMAGES:
            for c in data.CAMERAS:
                parts.append(
                    SpatialSoftmax(KEYPOINTS, name=f"kp_{c}")(feats[c])
                )
        x = jnp.concatenate(parts, axis=-1)
        x = nn.relu(nn.Dense(HIDDEN)(x))
        x = nn.relu(nn.Dense(HIDDEN)(x))
        out = nn.Dense(CHUNK * 6)(x)
        return out.reshape(-1, CHUNK, 6)


body, backbone_vars = resnet.load() # frozen
head = BC()
tx = optax.adam(LR)

def features(backbone_vars, batch):
    """raw uint8 batch -> (resnet feature maps per camera, state)"""
    images, state = data.preprocess(batch["images"], batch["state"])
    feats = {}
    for c in data.CAMERAS:
        feats[c] = body.apply(backbone_vars, images[c], mutable=False)
    return feats, state

def loss_fn(params, backbone_vars, batch):
    feats, state = features(backbone_vars, batch)
    pred = head.apply({"params": params}, feats, state) # (B, CHUNK, 6)
    err = jnp.abs(pred - batch["action"]).mean(-1) # (B, CHUNK)
    keep = ~batch["is_pad"]
    return (err * keep).sum() / keep.sum()

@jax.jit
def train_step(params, opt_state, backbone_vars, batch):
    loss, grads = jax.value_and_grad(loss_fn)(params, backbone_vars, batch)
    updates, opt_state = tx.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss

eval_loss = jax.jit(loss_fn)

def evaluate(params, batches):
    losses = []
    for b in batches:
        losses.append(float(eval_loss(params, backbone_vars, b)))
    return np.mean(losses)

def save(params, step):
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "params": jax.device_get(params),
        "step": step,
        "config": {
            "chunk": CHUNK,
            "keypoints": KEYPOINTS,
            "hidden": HIDDEN,
            "use_images": USE_IMAGES,
        },
        "stats": {  # must travel with the weights
            "state_mean": data.STATE_MEAN, "state_std": data.STATE_STD,
            "action_mean": data.ACTION_MEAN, "action_std": data.ACTION_STD,
        },
    }
    with open(OUT / f"step_{step}.pkl", "wb") as f:
        pickle.dump(ckpt, f)

if __name__ == "__main__":
    train_iter = data.batches(BATCH, CHUNK, SEED, episodes=data.TRAIN)
    val_iter = data.batches(BATCH, CHUNK, SEED + 1, episodes=data.VAL)
    val_batches = []
    for _ in range(N_EVAL):
        val_batches.append(next(val_iter))

    # how do trivial predictors perform?
    zero, copy = [], []
    for b in val_batches:
        state_z = (b["state"] - data.STATE_MEAN) / data.STATE_STD
        zero.append(np.abs(b["action"]).mean()) # always predict the mean
        copy.append(np.abs(b["action"][:, 0] - state_z).mean()) # a = state
    print(f"baselines on val: mean {np.mean(zero):.3f}  "
          f"copy-state {np.mean(copy):.3f}")

    batch = next(train_iter)
    feats, state = features(backbone_vars, batch)
    params = head.init(jax.random.PRNGKey(SEED), feats, state)["params"]
    opt_state = tx.init(params)
    n_params = sum(x.size for x in jax.tree.leaves(params))
    print(f"head parameters: {n_params:,}")

    t0 = time.time()
    for step in range(1, STEPS + 1):
        if not OVERFIT:
            batch = next(train_iter) # overfit flag keeps training on the first
        params, opt_state, loss = train_step(
            params, opt_state, backbone_vars, batch
        )
        if step % LOG_EVERY == 0:
            loss = float(loss) # waits for the gpu, so dt below is honest
            ms = (time.time() - t0) / LOG_EVERY * 1000
            print(f"step {step}  train {loss:.4f}  {ms:.0f} ms/step")
            t0 = time.time()
        if step % EVAL_EVERY == 0:
            print(f"step {step}  val {evaluate(params, val_batches):.4f}")
    save(params, STEPS)
