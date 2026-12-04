#!/usr/bin/env python3
"""
Train 16-channel Sobel-perception Neural Cellular Automata (Mordvintsev et al., 2020)
for self-healing Bio-CAD morphologies and export lightweight JSON weight packs.

Usage:
    python3 scripts/train_nca.py --out-dir src/weights --seed 42
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


GRID_SIZE = 20
CHANNELS = 16
HIDDEN_DIM = 64
FIRE_RATE = 0.5
ALIVE_ALPHA = 0.1


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_target_ring(size: int = GRID_SIZE) -> np.ndarray:
    """Annular biocompatible vascular ring centered at (9.5, 9.5) for 20x20 grid."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    r = np.hypot(x - cx, y - cy)

    outer = 7.2
    inner = 3.3
    mask_out = np.clip(outer + 0.5 - r, 0.0, 1.0)
    mask_in = np.clip(r - (inner - 0.5), 0.0, 1.0)
    alpha = np.clip(mask_out * mask_in, 0.0, 1.0)

    mid = 0.5 * (outer + inner)
    rim = np.exp(-((r - mid) / 1.5) ** 2)
    red = (0.18 + 0.08 * (1.0 - rim)) * alpha
    green = (0.74 + 0.10 * rim) * alpha
    blue = (0.62 + 0.08 * (1.0 - rim)) * alpha
    return np.stack([red, green, blue, alpha], axis=0).astype(np.float32)


def make_soft_gripper(size: int = GRID_SIZE) -> np.ndarray:
    """Symmetrical two-jaw soft pneumatic gripper connected through a central palm (20x20)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5

    d_palm = np.maximum(np.abs(x - (cx - 2.5)) - 3.5, np.abs(y - cy) - 3.2)
    d_hinge = np.maximum(np.abs(x - (cx + 0.7)) - 2.3, np.abs(y - cy) - 2.3)

    y_up = cy - 4.2 + 0.055 * ((x - (cx + 1.5)) ** 2)
    in_x_jaw = (x >= cx - 3.0) & (x <= cx + 7.0)
    d_jaw_up = np.where(
        in_x_jaw,
        np.abs(y - y_up) - 1.45,
        np.hypot(x - np.clip(x, cx - 3.0, cx + 7.0), y - y_up) - 1.45,
    )

    y_lo = cy + 4.2 - 0.055 * ((x - (cx + 1.5)) ** 2)
    d_jaw_lo = np.where(
        in_x_jaw,
        np.abs(y - y_lo) - 1.45,
        np.hypot(x - np.clip(x, cx - 3.0, cx + 7.0), y - y_lo) - 1.45,
    )

    sdf = np.minimum(np.minimum(d_palm, d_hinge), np.minimum(d_jaw_up, d_jaw_lo))
    alpha = np.clip(0.5 - sdf, 0.0, 1.0)

    core = np.clip(-sdf / 1.5, 0.0, 1.0)
    red = (0.80 + 0.08 * core) * alpha
    green = (0.46 + 0.08 * core) * alpha
    blue = (0.20 + 0.06 * (1.0 - core)) * alpha
    return np.stack([red, green, blue, alpha], axis=0).astype(np.float32)


def make_porous_patch(size: int = GRID_SIZE) -> np.ndarray:
    """Rounded square tissue patch with 4 symmetric circular fenestration pores (20x20)."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5

    qx = np.maximum(np.abs(x - cx) - 5.2, 0.0)
    qy = np.maximum(np.abs(y - cy) - 5.2, 0.0)
    d_outer = np.hypot(qx, qy) - 1.5

    d_pores = np.full_like(d_outer, 1e6)
    for sx in (-3.1, 3.1):
        for sy in (-3.1, 3.1):
            d_pores = np.minimum(d_pores, np.hypot(x - (cx + sx), y - (cy + sy)) - 1.55)

    sdf = np.maximum(d_outer, -d_pores)
    alpha = np.clip(0.5 - sdf, 0.0, 1.0)

    rim = np.exp(-(np.abs(sdf) / 1.1) ** 2)
    red = (0.20 + 0.08 * rim) * alpha
    green = (0.76 + 0.08 * (1.0 - rim)) * alpha
    blue = (0.54 + 0.08 * rim) * alpha
    return np.stack([red, green, blue, alpha], axis=0).astype(np.float32)


SHAPES: dict[str, tuple[str, str, tuple[int, int], Callable[[int], np.ndarray]]] = {
    "target-ring": (
        "Target Ring (Vascular Annulus)",
        "Closed vascular annulus that heals severed arc gaps from local Sobel asymmetry.",
        (4, 10),
        make_target_ring,
    ),
    "soft-gripper": (
        "Soft Gripper (2-Jaw Actuator)",
        "Bilateral soft elastomer pincer that regrows amputated jaws without a central controller.",
        (10, 10),
        make_soft_gripper,
    ),
    "porous-patch": (
        "Porous Bio-Patch (4-Fenestration)",
        "Fenestrated scaffold sheet maintaining load-bearing pores under tissue excision.",
        (10, 10),
        make_porous_patch,
    ),
}


class SobelNCA(nn.Module):
    """Mordvintsev et al. (2020) 16-channel Neural Cellular Automaton."""

    def __init__(self, channels: int = CHANNELS, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.channels = channels
        self.hidden_dim = hidden_dim

        ident = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32
        )
        sobel_x = (
            torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32
            )
            / 8.0
        )
        sobel_y = (
            torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32
            )
            / 8.0
        )

        self.register_buffer("ident_k", ident[None, None, :, :].repeat(channels, 1, 1, 1))
        self.register_buffer("sx_k", sobel_x[None, None, :, :].repeat(channels, 1, 1, 1))
        self.register_buffer("sy_k", sobel_y[None, None, :, :].repeat(channels, 1, 1, 1))

        self.fc1 = nn.Conv2d(channels * 3, hidden_dim, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        y_id = F.conv2d(x, self.ident_k, padding=1, groups=self.channels)
        y_sx = F.conv2d(x, self.sx_k, padding=1, groups=self.channels)
        y_sy = F.conv2d(x, self.sy_k, padding=1, groups=self.channels)
        return torch.cat([y_id, y_sx, y_sy], dim=1)

    @staticmethod
    def alive_mask(x: torch.Tensor) -> torch.Tensor:
        alpha = x[:, 3:4, :, :]
        return (F.max_pool2d(alpha, kernel_size=3, stride=1, padding=1) > ALIVE_ALPHA).float()

    def forward_step(self, x: torch.Tensor, fire_rate: float = FIRE_RATE) -> torch.Tensor:
        pre_alive = self.alive_mask(x)
        y = self.perceive(x)
        dx = self.fc2(F.relu(self.fc1(y)))
        stochastic = (
            torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) < fire_rate
        ).float()
        x_next = x + dx * stochastic
        post_alive = self.alive_mask(x_next)
        return x_next * (pre_alive * post_alive)


def make_seed(
    batch_size: int = 1,
    size: int = GRID_SIZE,
    seed_pos: tuple[int, int] = (10, 10),
) -> torch.Tensor:
    seed = torch.zeros(batch_size, CHANNELS, size, size, dtype=torch.float32)
    sx, sy = seed_pos
    seed[:, 3:, sy, sx] = 1.0
    return seed


def make_damage_mask(size: int, mode: str, rng: np.random.Generator) -> torch.Tensor:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    if mode == "circle":
        cx = rng.uniform(4.0, size - 4.0)
        cy = rng.uniform(4.0, size - 4.0)
        r = rng.uniform(3.6, 6.0)
        keep = np.hypot(x - cx, y - cy) > r
    elif mode == "half":
        side = int(rng.integers(0, 4))
        cut = rng.uniform(7.5, 12.5)
        if side == 0:
            keep = x < cut
        elif side == 1:
            keep = x > size - cut
        elif side == 2:
            keep = y < cut
        else:
            keep = y > size - cut
    else:
        cx = (size - 1) * 0.5 + rng.uniform(-1.5, 1.5)
        cy = (size - 1) * 0.5 + rng.uniform(-1.5, 1.5)
        ang0 = rng.uniform(-math.pi, math.pi)
        ang = np.arctan2(y - cy, x - cx)
        diff = np.abs((ang - ang0 + math.pi) % (2.0 * math.pi) - math.pi)
        keep = diff > rng.uniform(0.95, 1.45)
    return torch.from_numpy(keep.astype(np.float32))[None, None, :, :]


def apply_fractional_cut(
    x: np.ndarray,
    target_fraction: float = 0.35,
    mode: str = "right-half",
) -> tuple[np.ndarray, float]:
    """Erase ~target_fraction of living cells (alpha > 0.1) in a contiguous scalpel sweep."""
    out = x.copy()
    alpha = out[0, 3]
    alive_coords = np.argwhere(alpha > 0.1)
    if len(alive_coords) == 0:
        return out, 0.0

    ys = alive_coords[:, 0]
    xs = alive_coords[:, 1]
    order = np.argsort(xs, kind="stable") if mode == "right-half" else np.argsort(ys, kind="stable")
    if mode in ("right-half", "bottom-half"):
        order = order[::-1]
    target_count = max(1, int(round(len(alive_coords) * target_fraction)))
    chosen = alive_coords[order[:target_count]]
    for r, c in chosen:
        out[0, :, r, c] = 0.0
    actual_frac = len(chosen) / float(len(alive_coords))
    return out, actual_frac


def numpy_step_from_weights(
    cells: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    rng: np.random.Generator,
    fire_rate: float = FIRE_RATE,
) -> np.ndarray:
    """Exact NumPy replica of browser float32 inference using quantized weights."""
    _, _, H, W = cells.shape
    alpha = cells[0, 3]
    pad_a = np.pad(alpha, 1, mode="constant")
    pre_alive = np.zeros((H, W), dtype=np.float32)
    for dr in range(3):
        for dc in range(3):
            pre_alive = np.maximum(pre_alive, pad_a[dr : dr + H, dc : dc + W])
    pre_mask = pre_alive > ALIVE_ALPHA

    pad = np.pad(cells[0], ((0, 0), (1, 1), (1, 1)), mode="constant")
    p_id = cells[0]
    p_sx = (
        (-pad[:, :-2, :-2] + pad[:, :-2, 2:])
        + 2.0 * (-pad[:, 1:-1, :-2] + pad[:, 1:-1, 2:])
        + (-pad[:, 2:, :-2] + pad[:, 2:, 2:])
    ) / 8.0
    p_sy = (
        (-pad[:, :-2, :-2] - 2.0 * pad[:, :-2, 1:-1] - pad[:, :-2, 2:])
        + (pad[:, 2:, :-2] + 2.0 * pad[:, 2:, 1:-1] + pad[:, 2:, 2:])
    ) / 8.0
    perc = np.concatenate([p_id, p_sx, p_sy], axis=0).reshape(CHANNELS * 3, H * W)

    hidden = np.maximum(0.0, w1 @ perc + b1[:, None])
    delta = (w2 @ hidden + b2[:, None]).reshape(CHANNELS, H, W)

    fire = (rng.random((H, W)) < fire_rate).astype(np.float32)
    nxt = cells[0] + delta * fire[None, :, :]

    pad_na = np.pad(nxt[3], 1, mode="constant")
    post_alive = np.zeros((H, W), dtype=np.float32)
    for dr in range(3):
        for dc in range(3):
            post_alive = np.maximum(post_alive, pad_na[dr : dr + H, dc : dc + W])
    post_mask = post_alive > ALIVE_ALPHA
    alive = (pre_mask & post_mask).astype(np.float32)
    return (nxt * alive[None, :, :])[None, :, :, :].astype(np.float32)


def evaluate_quantized_recovery(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    target_rgba: np.ndarray,
    seed_pos: tuple[int, int] = (10, 10),
    grow_ticks: int = 96,
    cut_fraction: float = 0.35,
    recover_ticks: int = 120,
    seed: int = 123,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    x = make_seed(1, GRID_SIZE, seed_pos).numpy().astype(np.float32)
    for _ in range(grow_ticks):
        x = numpy_step_from_weights(x, w1, b1, w2, b2, rng)

    pre_l2 = float(np.sqrt(np.sum((x[0, :4] - target_rgba) ** 2)))
    x_cut, actual_frac = apply_fractional_cut(x, target_fraction=cut_fraction, mode="right-half")
    cut_l2 = float(np.sqrt(np.sum((x_cut[0, :4] - target_rgba) ** 2)))

    x_rec = x_cut
    for _ in range(recover_ticks):
        x_rec = numpy_step_from_weights(x_rec, w1, b1, w2, b2, rng)

    rec_l2 = float(np.sqrt(np.sum((x_rec[0, :4] - target_rgba) ** 2)))
    recovery_pct = (1.0 - rec_l2 / max(1e-8, cut_l2)) * 100.0
    return {
        "pre_l2": pre_l2,
        "cut_l2": cut_l2,
        "rec_120_l2": rec_l2,
        "recovery_pct": recovery_pct,
        "actual_cut_fraction": actual_frac,
    }


def round_list(arr: np.ndarray, decimals: int = 4) -> list[float]:
    return [float(f"{v:.{decimals}f}") for v in arr.ravel().tolist()]


def train_shape(
    shape_id: str,
    target_rgba_np: np.ndarray,
    seed_pos: tuple[int, int],
    steps: int,
    seed: int,
) -> tuple[SobelNCA, dict[str, float], int]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = SobelNCA(CHANNELS, HIDDEN_DIM)
    target_t = torch.from_numpy(target_rgba_np)[None, :, :, :]

    pool_size = 64
    batch_size = 4
    pool = make_seed(pool_size, GRID_SIZE, seed_pos)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[1000, 1600, 2050], gamma=0.35
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_score = -1e9
    best_eval: dict[str, float] = {}
    steps_run = 0

    for step in range(1, steps + 1):
        steps_run = step
        batch_idx = rng.choice(pool_size, size=batch_size, replace=False)
        x = pool[batch_idx].clone()

        with torch.no_grad():
            losses = ((x[:, :4] - target_t) ** 2).mean(dim=(1, 2, 3))
            order = torch.argsort(losses, descending=True)
            x = x[order]
            x[0] = make_seed(1, GRID_SIZE, seed_pos)[0]
            for row_i in range(1, batch_size):
                if float(x[row_i, 3].max()) <= ALIVE_ALPHA:
                    x[row_i] = make_seed(1, GRID_SIZE, seed_pos)[0]
            if step > 150:
                dmg_slots = 2 if step > 400 else 1
                modes = ["half", "circle", "wedge"]
                for k in range(dmg_slots):
                    idx_slot = batch_size - 1 - k
                    dmg = make_damage_mask(GRID_SIZE, modes[(step + k) % len(modes)], rng)
                    if float((x[idx_slot, 3] * dmg[0, 0]).max()) > ALIVE_ALPHA:
                        x[idx_slot] = x[idx_slot] * dmg[0]

        n_iter = int(rng.integers(48, 80))
        for _ in range(n_iter):
            x = model.forward_step(x, FIRE_RATE)

        rgba = x[:, :4]
        recon_loss = F.mse_loss(rgba, target_t.expand_as(rgba))
        overflow_loss = (x - x.clamp(-4.0, 4.0)).abs().mean()
        loss = recon_loss + 0.002 * overflow_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            pool[batch_idx] = x.detach()

        should_eval = (step % 200 == 0) or (step >= 1200 and step % 50 == 0) or (step == steps)
        if should_eval:
            w1_q = np.round(model.fc1.weight.detach().numpy().reshape(HIDDEN_DIM, CHANNELS * 3), 4).astype(np.float32)
            b1_q = np.round(model.fc1.bias.detach().numpy(), 4).astype(np.float32)
            w2_q = np.round(model.fc2.weight.detach().numpy().reshape(CHANNELS, HIDDEN_DIM), 4).astype(np.float32)
            b2_q = np.zeros(CHANNELS, dtype=np.float32)

            ev1 = evaluate_quantized_recovery(w1_q, b1_q, w2_q, b2_q, target_rgba_np, seed_pos, seed=123)
            ev2 = evaluate_quantized_recovery(w1_q, b1_q, w2_q, b2_q, target_rgba_np, seed_pos, seed=456)
            score = min(ev1["recovery_pct"], ev2["recovery_pct"])
            avg_rec = 0.5 * (ev1["recovery_pct"] + ev2["recovery_pct"])
            print(
                f"[{shape_id}] step {step:4d}/{steps} | loss={float(recon_loss.detach()):.5f} | "
                f"preL2={ev1['pre_l2']:.2f} | minRec={score:.1f}% | avgRec={avg_rec:.1f}%",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_eval = {
                    "pre_l2": 0.5 * (ev1["pre_l2"] + ev2["pre_l2"]),
                    "cut_l2": 0.5 * (ev1["cut_l2"] + ev2["cut_l2"]),
                    "rec_120_l2": 0.5 * (ev1["rec_120_l2"] + ev2["rec_120_l2"]),
                    "recovery_pct": avg_rec,
                    "min_recovery_pct": score,
                }
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if step >= 1200 and score >= 85.0 and ev1["pre_l2"] < 1.7:
                print(f"[{shape_id}] Early stop: both seeds >= 85% recovery gate cleanly.", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_eval, steps_run


def save_pack(
    out_dir: Path,
    shape_id: str,
    title: str,
    description: str,
    seed_pos: tuple[int, int],
    model: SobelNCA,
    target_rgba_np: np.ndarray,
    eval_res: dict[str, float],
    seed: int,
    steps_run: int,
) -> Path:
    w1_arr = model.fc1.weight.detach().numpy().reshape(HIDDEN_DIM, CHANNELS * 3)
    b1_arr = model.fc1.bias.detach().numpy()
    w2_arr = model.fc2.weight.detach().numpy().reshape(CHANNELS, HIDDEN_DIM)
    b2_arr = np.zeros(CHANNELS, dtype=np.float32)

    target_hwc = np.transpose(target_rgba_np, (1, 2, 0))
    target_u8 = np.clip(np.round(target_hwc * 255.0), 0, 255).astype(np.uint8)
    target_b64 = base64.b64encode(target_u8.tobytes()).decode("ascii")

    pack = {
        "id": shape_id,
        "name": title,
        "description": description,
        "gridSize": GRID_SIZE,
        "channels": CHANNELS,
        "hiddenDim": HIDDEN_DIM,
        "fireRate": FIRE_RATE,
        "aliveAlpha": ALIVE_ALPHA,
        "seedPos": [seed_pos[0], seed_pos[1]],
        "w1": round_list(w1_arr, 4),
        "b1": round_list(b1_arr, 4),
        "w2": round_list(w2_arr, 4),
        "b2": round_list(b2_arr, 4),
        "targetRgbaBase64": target_b64,
        "trainingMeta": {
            "seed": seed,
            "steps": steps_run,
            "preL2": round(eval_res["pre_l2"], 4),
            "cut35L2": round(eval_res["cut_l2"], 4),
            "rec120L2": round(eval_res["rec_120_l2"], 4),
            "cut35RecoveryPct": round(eval_res["recovery_pct"], 2),
        },
    }

    out_path = out_dir / f"{shape_id}.json"
    out_path.write_text(json.dumps(pack, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[{shape_id}] Saved {out_path} ({size_kb:.1f} KB)", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Bio-CAD self-healing NCA packs.")
    parser.add_argument("--out-dir", type=Path, default=Path("src/weights"))
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=list(SHAPES.keys()),
        choices=list(SHAPES.keys()),
    )
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for idx, shape_id in enumerate(args.shapes):
        title, desc, seed_pos, fn = SHAPES[shape_id]
        target_rgba = fn(GRID_SIZE)
        shape_seed = args.seed + idx * 101
        model, eval_res, steps_run = train_shape(
            shape_id, target_rgba, seed_pos, args.steps, shape_seed
        )

        if eval_res.get("min_recovery_pct", 0.0) < 78.0:
            raise RuntimeError(
                f"{shape_id} failed >= 78% worst-of-2-seeds 35%-cut recovery self-check: got {eval_res.get('min_recovery_pct', 0.0):.2f}%"
            )

        save_pack(
            args.out_dir,
            shape_id,
            title,
            desc,
            seed_pos,
            model,
            target_rgba,
            eval_res,
            shape_seed,
            steps_run,
        )

    print(f"All NCA weight packs trained & verified in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
