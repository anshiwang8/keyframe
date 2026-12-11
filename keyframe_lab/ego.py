"""Synthetic drone ego-motion on DAVIS clips.

Each clip is re-rendered through a virtual camera that rotates like a small drone's gimbal-less
body: slow sway (sum of 0.2-1.2 Hz sinusoids) plus wind jitter (low-passed noise), yaw/pitch
full amplitude, roll half. A pure rotation maps image to image by a homography
H = K_out R K^-1, so the render is exact (no parallax needed). Motion blur averages 5 renders
across a half-frame exposure. GT person masks get the same warp (nearest).

A fake gyro reports each frame's relative rotation with white noise and a constant bias per
axis, and `homs_gyro[t]` is the homography that relative rotation implies (frame t-1 -> t).
Everything is seeded by the clip name and level, so every script renders the same frames.
"""

from __future__ import annotations

import zlib

import cv2
import numpy as np

LEVELS = {  # sway amplitude, jitter amplitude (deg); gyro noise (deg/frame), bias (deg/s)
    "mild": dict(sway=3.0, jitter=0.5, noise=0.05, bias=0.5),
    "strong": dict(sway=8.0, jitter=1.5, noise=0.05, bias=0.5),
}
F = 700.0  # px, ~63 deg horizontal FOV on 854 wide
ZOOM = 1.15  # output focal / input focal, hides most of the black border


def _rot(yaw, pitch, roll):
    r, _ = cv2.Rodrigues(np.array([0.0, np.radians(yaw), 0.0]))
    p, _ = cv2.Rodrigues(np.array([np.radians(pitch), 0.0, 0.0]))
    q, _ = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(roll)]))
    return q @ p @ r


class Trajectory:
    def __init__(self, seq: str, level: str, n: int, fps: float):
        cfg = LEVELS[level]
        rng = np.random.default_rng(zlib.crc32(f"{seq}/{level}".encode()))
        self.fps, self.cfg = fps, cfg
        self.freqs = rng.uniform(0.2, 1.2, (3, 3))
        self.phases = rng.uniform(0, 2 * np.pi, (3, 3))
        amp = rng.uniform(0.5, 1.0, (3, 3))
        self.amps = amp / amp.sum(1, keepdims=True) * cfg["sway"]
        self.amps[2] *= 0.5  # roll
        # jitter: white noise low-passed to ~4 Hz, sampled at 8x the frame rate
        m = (n + 4) * 8
        w = rng.normal(size=(3, m))
        k = cv2.getGaussianKernel(25, 8 * fps / (2 * np.pi * 4)).ravel()
        j = np.stack([np.convolve(x, k, mode="same") for x in w])
        self.jit = j / (j.std(1, keepdims=True) + 1e-9) * cfg["jitter"]
        self.jit[2] *= 0.5

    def angles(self, t: float) -> np.ndarray:
        """(yaw, pitch, roll) in degrees at frame time t (frames, may be fractional)."""
        s = t / self.fps
        sway = (self.amps * np.sin(2 * np.pi * self.freqs * s + self.phases)).sum(1)
        x = (t + 2) * 8
        i = int(np.floor(x))
        a = x - i
        jit = self.jit[:, i] * (1 - a) + self.jit[:, i + 1] * a
        return sway + jit

    def R(self, t: float) -> np.ndarray:
        return _rot(*self.angles(t))


def intrinsics(w, h):
    K = np.array([[F, 0, w / 2], [0, F, h / 2], [0, 0, 1]])
    Ko = K.copy()
    Ko[0, 0] = Ko[1, 1] = F * ZOOM
    return K, Ko


def render(
    seq: str, level: str, frames: np.ndarray, gt: np.ndarray, fps: float = 24.0, blur: bool = True
):
    """-> frames_out (T,H,W,3) uint8, gt_out (T,H,W) bool, homs_gyro (T,3,3), homs_true (T,3,3)."""
    T, h, w = frames.shape[:3]
    tr = Trajectory(seq, level, T, fps)
    K, Ko = intrinsics(w, h)
    Ki, Koi = np.linalg.inv(K), np.linalg.inv(Ko)
    out = np.empty_like(frames)
    gto = np.empty(gt.shape, bool)
    rng = np.random.default_rng(zlib.crc32(f"gyro/{seq}/{level}".encode()))
    bias = rng.normal(0, tr.cfg["bias"], 3) / fps  # deg per frame
    homs_g = np.repeat(np.eye(3)[None], T, 0)
    homs_t = homs_g.copy()
    Rs = [tr.R(t) for t in range(T)]
    for t in range(T):
        H = Ko @ Rs[t] @ Ki
        if blur:
            acc = np.zeros((h, w, 3), np.float32)
            for dt in np.linspace(-0.25, 0.25, 5):
                Hs = Ko @ tr.R(t + dt) @ Ki
                acc += cv2.warpPerspective(frames[t], Hs, (w, h), flags=cv2.INTER_LINEAR)
            out[t] = (acc / 5 + 0.5).astype(np.uint8)
        else:
            out[t] = cv2.warpPerspective(frames[t], H, (w, h), flags=cv2.INTER_LINEAR)
        gto[t] = cv2.warpPerspective(gt[t].astype(np.uint8), H, (w, h), flags=cv2.INTER_NEAREST) > 0
        if t:
            Rrel = Rs[t] @ Rs[t - 1].T
            homs_t[t] = Ko @ Rrel @ Koi
            rv, _ = cv2.Rodrigues(Rrel)
            rv = rv.ravel() + np.radians(rng.normal(0, tr.cfg["noise"], 3) + bias)
            Rg, _ = cv2.Rodrigues(rv)
            homs_g[t] = Ko @ Rg @ Koi
    return out, gto, homs_g, homs_t
