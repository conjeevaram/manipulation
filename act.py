"""
act implementation!
"""

import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

import wandb
from tools import data, resnet

# training knobs
BATCH, STEPS = 16, 20_000
LR, LR_BACKBONE = 1e-4, 1e-5 # 10x lower lr for pretrained resnet, set to 0 to freeze
KL_WEIGHT = 10.0 # beta in the CVAE loss
CROP_PAD = 8 # random pixel shift during training to prevent memorizing static backgrounds
EVAL_EVERY, SAVE_EVERY = 500, 1000
OVERFIT = False # if true, train on a single batch as a sanity check
SEED = 0
OUT = Path("outputs") / f"act_{time.strftime('%Y%m%d_%H%M%S')}"  # new dir per launch
WANDB = True # false means console and log.jsonl only
PROJECT = "manipulation"
RUN = "act-finetune" if LR_BACKBONE > 0 else "act-frozen"


def sincos_1d(n, dim):
    """fixed 1d sinusoid embeddings so transformers know token order"""
    assert dim % 2 == 0
    omega = 1.0 / (10000 ** (jnp.arange(dim // 2) / (dim // 2)))
    ang = jnp.arange(n)[:, None] * omega[None, :]
    return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], -1)[None]


def sincos_2d(h, w, dim):
    """fixed 2d embeddings (half y, half x) to keep spatial layout
    flattening a resnet feature map erases patch positions, so fixed sinusoids
    bring geometry back"""
    assert dim % 4 == 0
    omega = 1.0 / (10000 ** (jnp.arange(dim // 4) / (dim // 4)))
    y, x = jnp.meshgrid(jnp.arange(h), jnp.arange(w), indexing="ij")
    ey = y.reshape(-1, 1) * omega[None, :]
    ex = x.reshape(-1, 1) * omega[None, :]
    emb = jnp.concatenate(
        [jnp.sin(ey), jnp.cos(ey), jnp.sin(ex), jnp.cos(ex)], -1
    )
    return emb[None]


def random_shift(img, key, pad=CROP_PAD):
    """random per image shift up to pad pixels via edge padding,
    prevents an unfrozen vision backbone (resnet) from memorizing static background pixels"""
    if pad == 0:
        return img

    def shift_one(x, k):
        p = jnp.pad(x, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        dy, dx = jax.random.randint(k, (2,), 0, 2 * pad + 1)
        return jax.lax.dynamic_slice(p, (dy, dx, 0), x.shape)

    return jax.vmap(shift_one)(img, jax.random.split(key, img.shape[0]))


class Block(nn.Module):
    """pre norm transformer block, optional cross attn to encoder memory"""

    dim: int
    heads: int
    dropout: float

    @nn.compact
    def __call__(self, x, mask=None, memory=None, train=False):

        def drop(y):
            return nn.Dropout(self.dropout, deterministic=not train)(y)

        h = nn.LayerNorm()(x)
        x = x + drop(nn.MultiHeadDotProductAttention(self.heads)(h, h, mask=mask))
        if memory is not None:
            h = nn.LayerNorm()(x)
            x = x + drop(nn.MultiHeadDotProductAttention(self.heads)(h, memory))
        h = nn.LayerNorm()(x)
        return x + drop(nn.Dense(self.dim)(drop(nn.relu(nn.Dense(4 * self.dim)(h)))))


class StyleEncoder(nn.Module):
    """cvae encoder - compresses a demo chunk into latent style var z
    prevents mode averaging in multimodal data, set to 0 at runtime"""

    chunk: int
    dim: int
    heads: int
    layers: int
    latent: int
    dropout: float

    @nn.compact
    def __call__(self, state, action, is_pad, train=False):
        B, dim = state.shape[0], self.dim
        # aggregate into a single summary vector
        cls = self.param("cls", nn.initializers.normal(0.02), (1, 1, dim))
        cls = jnp.broadcast_to(cls, (B, 1, dim))
        s = nn.Dense(dim)(state)[:, None]
        a = nn.Dense(dim)(action)
        x = jnp.concatenate([cls, s, a], 1) + sincos_1d(2 + self.chunk, dim)

        # prevent real tokens from attending to padded actions (near ep ends)
        ok = jnp.concatenate([jnp.ones((B, 2), bool), ~is_pad], axis=1)
        mask = ok[:, None, None, :]
        for _ in range(self.layers):
            x = Block(dim, self.heads, self.dropout)(x, mask=mask, train=train)
        stats = nn.Dense(2 * self.latent)(nn.LayerNorm()(x[:, 0]))
        mu = stats[:, : self.latent]
        # clamp log variance so exp(logvar) in the KL term cant overflow early in training
        logvar = jnp.clip(stats[:, self.latent :], -10.0, 10.0)
        return mu, logvar


class ACT(nn.Module):
    """cvae decoder / policy: camera features + joint state + z -> action chunk
    encoder fuses camera patches, joints, and z via self attn; decoder uses
    fixed queries to cross attend and predict the chunk"""

    action_dim: int = 6
    chunk: int = 100
    dim: int = 256
    heads: int = 8
    enc_layers: int = 4
    dec_layers: int = 4
    style_layers: int = 2
    latent: int = 32
    dropout: float = 0.1

    @nn.compact
    def __call__(self, feats, state, action=None, is_pad=None, noise=None, train=False):
        """pass action, is_pad, noise at train time, omit at test time for z = 0"""
        B, dim = state.shape[0], self.dim
        if action is None:
            # for rollout, fix z to the prior mean (zero) for deterministic actions
            mu = logvar = jnp.zeros((B, self.latent))
            z = mu
        else:
            assert is_pad is not None and noise is not None
            mu, logvar = StyleEncoder(
                self.chunk, dim, self.heads, self.style_layers, self.latent, self.dropout
            )(state, action, is_pad, train=train)
            # reparam trick so gradients flow through sampling
            z = mu + jnp.exp(0.5 * logvar) * noise

        context = jnp.concatenate(
            [nn.Dense(dim)(z)[:, None], nn.Dense(dim)(state)[:, None]], 1
        )
        init = nn.initializers.normal(0.02)
        tokens = [context + self.param("pos_context", init, (1, 2, dim))]
        for c in data.CAMERAS:
            _, H, W, C = feats[c].shape
            f = nn.Dense(dim)(feats[c].reshape(B, H * W, C))
            # learned per cam tag tells the encoder which viewpoint each patch came from
            cam_tag = self.param(f"cam_{c}", init, (1, 1, dim))
            tokens.append(f + sincos_2d(H, W, dim) + cam_tag)

        memory = jnp.concatenate(tokens, axis=1)
        for _ in range(self.enc_layers):
            memory = Block(dim, self.heads, self.dropout)(memory, train=train)
        memory = nn.LayerNorm()(memory)

        # detr styke parallel decoding
        x = jnp.broadcast_to(sincos_1d(self.chunk, dim), (B, self.chunk, dim))
        for _ in range(self.dec_layers):
            x = Block(dim, self.heads, self.dropout)(x, memory=memory, train=train)
        out = nn.Dense(self.action_dim)(nn.LayerNorm()(x))
        return out, mu, logvar


def masked_mean(err, keep):
    return (err * keep).sum() / jnp.maximum(keep.sum(), 1)


def l1_loss(pred, action, is_pad):
    return masked_mean(jnp.abs(pred - action).mean(-1), ~is_pad)


def extract_features(body, backbone_params, backbone_stats, batch, key=None):
    """run resnet over each camera"""
    images, state = data.preprocess(batch["images"], batch["state"])
    vars_ = {**backbone_stats, "params": backbone_params}
    feats = {}
    for i, c in enumerate(data.CAMERAS):
        img = images[c]
        if key is not None:
            img = random_shift(img, jax.random.fold_in(key, i))
        f = body.apply(vars_, img, mutable=False)
        # skip the backward pass when frozen
        feats[c] = jax.lax.stop_gradient(f) if LR_BACKBONE == 0 else f
    return feats, state


def decay_mask(params):
    return jax.tree_util.tree_map_with_path(
        lambda path, _: getattr(path[-1], "key", None) == "kernel", params
    )


def make_optimizer():
    """adamw with global grad clipping and a discrete lr for resnet"""
    backbone_opt = (
        optax.adamw(LR_BACKBONE, weight_decay=1e-4, mask=decay_mask)
        if LR_BACKBONE > 0
        else optax.set_to_zero()
    )
    return optax.chain(
        optax.clip_by_global_norm(10.0),
        optax.multi_transform(
            {
                "head": optax.adamw(LR, weight_decay=1e-4, mask=decay_mask),
                "backbone": backbone_opt,
            },
            lambda p: {k: jax.tree.map(lambda _, k=k: k, v) for k, v in p.items()},
        ),
    )


def save(head, params, backbone_stats, step, name=None):
    """save weights + arch config, camera order, and normalization stats"""
    OUT.mkdir(parents=True, exist_ok=True)
    finetune = LR_BACKBONE > 0
    ckpt = {
        "params": jax.device_get(params["head"]),
        "backbone_params": jax.device_get(params["backbone"]) if finetune else None,
        "backbone_stats": jax.device_get(backbone_stats) if finetune else None,
        "step": step,
        # rebuild at rollout with ACT(**ckpt["config"])
        "config": asdict(head),
        "cameras": list(data.CAMERAS),
        "finetune_backbone": finetune,
        "stats": {
            "state_mean": data.STATE_MEAN, "state_std": data.STATE_STD,
            "action_mean": data.ACTION_MEAN, "action_std": data.ACTION_STD,
        },
    }
    with open(OUT / (name or f"step_{step}.pkl"), "wb") as f:
        pickle.dump(ckpt, f)


def log(step, **metrics):
    parts = [f"step {step}"]
    for name, value in metrics.items():
        if isinstance(value, float):
            parts.append(f"{name} {value:.4f}")
        else:
            parts.append(f"{name} {value}")
    line = "  ".join(parts)
    print(line, flush=True)
    with open(OUT / "console.log", "a") as f:
        f.write(line + "\n")
    with open(OUT / "log.jsonl", "a") as f:
        f.write(json.dumps({"step": step, **metrics}) + "\n")
    wandb.log(metrics, step=step)


def main():
    body, backbone_vars = resnet.load()
    backbone_stats = {k: v for k, v in backbone_vars.items() if k != "params"}
    head = ACT()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"writing to {OUT}", flush=True)
    open(OUT / "log.jsonl", "w").close()

    wandb.init(
        mode="online" if WANDB else "disabled",
        project=PROJECT,
        name=RUN,
        config={
            "BATCH": BATCH, "STEPS": STEPS, "LR": LR, "LR_BACKBONE": LR_BACKBONE,
            "KL_WEIGHT": KL_WEIGHT, "CROP_PAD": CROP_PAD, "SEED": SEED,
            "OVERFIT": OVERFIT, **asdict(head),
        },
    )
    tx = make_optimizer()

    def loss_fn(params, batch, key):
        k_aug, k_z, k_drop = jax.random.split(key, 3)
        feats, state = extract_features(body, params["backbone"], backbone_stats, batch, k_aug)
        noise = jax.random.normal(k_z, (state.shape[0], head.latent))
        pred, mu, logvar = cast(tuple[Any, Any, Any], head.apply(
            {"params": params["head"]}, feats, state,
            batch["action"], batch["is_pad"], noise,
            train=True, rngs={"dropout": k_drop},
        ))
        l1 = l1_loss(pred, batch["action"], batch["is_pad"])
        # kl pulls the encoder toward normal dist so z = 0 is valid at test time
        kl = (-0.5 * (1 + logvar - mu**2 - jnp.exp(logvar)).sum(-1)).mean()
        return l1 + KL_WEIGHT * kl, (l1, kl)

    @jax.jit
    def train_step(params, opt_state, batch, key):
        (_, (l1, kl)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch, key)
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, l1, kl

    @jax.jit
    def predict(params, batch):
        """action chunk at test time (z = 0)"""
        feats, state = extract_features(body, params["backbone"], backbone_stats, batch)
        pred, _, _ = cast(
            tuple[Any, Any, Any],
            head.apply({"params": params["head"]}, feats, state, train=False),
        )
        return pred

    def evaluate(params, batches):
        return float(np.mean([
            l1_loss(predict(params, b), b["action"], b["is_pad"]) for b in batches
        ]))

    train_iter = data.batches(BATCH, head.chunk, SEED, episodes=data.TRAIN)

    eval_sets = {
        "val": (data.VAL, SEED + 1),
        "val_new": (data.VAL_NEW, SEED + 2),
    }
    eval_batches = {}
    for name, (episodes, seed) in eval_sets.items():
        it = data.batches(BATCH, head.chunk, seed, episodes=episodes)
        eval_batches[name] = [next(it) for _ in range(10)]
    val_batches = eval_batches["val"]

    # calibrate loss scale with two trivial baselines (mean, and continue action)
    zero, copy = [], []
    for b in val_batches:
        keep = ~b["is_pad"]
        hold = data.normalize_action(b["state"])[:, None]
        zero.append(masked_mean(np.abs(b["action"]).mean(-1), keep))
        copy.append(masked_mean(np.abs(b["action"] - hold).mean(-1), keep))
    log(0, baseline_mean=float(np.mean(zero)), baseline_hold=float(np.mean(copy)))

    batch = next(train_iter)
    assert batch["action"].shape == (BATCH, head.chunk, head.action_dim)
    feats, state = extract_features(body, backbone_vars["params"], backbone_stats, batch)
    key = jax.random.PRNGKey(SEED)
    head_vars = head.init(
        key, feats, state, batch["action"], batch["is_pad"], jnp.zeros((BATCH, head.latent))
    )
    params = {"head": head_vars["params"], "backbone": backbone_vars["params"]}
    opt_state = tx.init(params)
    n_head = sum(x.size for x in jax.tree.leaves(params["head"]))
    n_body = sum(x.size for x in jax.tree.leaves(params["backbone"]))
    log(0, params_head=n_head, params_backbone=n_body)

    best_val = float("inf")
    t0 = time.time()
    for step in range(1, STEPS + 1):
        if not OVERFIT:
            batch = next(train_iter)
        step_key = jax.random.fold_in(key, step)
        params, opt_state, l1, kl = train_step(params, opt_state, batch, step_key)
        if step % 50 == 0:
            l1 = float(l1) # forces jax to finish gpu work so the step timing below is accurate
            ms = (time.time() - t0) / 50 * 1000
            log(step, l1=l1, kl=float(kl), ms=ms)
            t0 = time.time()
        if step % EVAL_EVERY == 0:
            scores = {n: evaluate(params, b) for n, b in eval_batches.items()}
            val, val_new = scores["val"], scores["val_new"]
            log(step, **scores)
            if val + val_new < best_val:
                best_val = val + val_new
                save(head, params, backbone_stats, step, name="best.pkl")
        if step % SAVE_EVERY == 0:
            save(head, params, backbone_stats, step)
    save(head, params, backbone_stats, STEPS)
    wandb.finish()


if __name__ == "__main__":
    main()
