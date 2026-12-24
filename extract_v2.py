"""MSRGesture3D v2 features. Candidates are computed here; evaluate_v2.py picks among them
using training subjects only. Resumable: re-run until 'remaining 0'."""
import argparse, ctypes as C, os, time
import cv2
import numpy as np
import hopc
from hopc import _p, _eigen, _lib, U

GEOMETRY = {"A": dict(sigma=0.20, smooth=0.0),   # raw depth
            "B": dict(sigma=0.20, smooth=2.0),   # masked Gaussian smoothing (pixels)
            "C": dict(sigma=0.35, smooth=2.0)}   # larger support radius
HOL = {"653p": ((6, 5, 3), 1.3), "653": ((6, 5, 3), 0), "655p": ((6, 5, 5), 1.3), "655": ((6, 5, 5), 0)}
LOC = {"rot1": (True, 1), "rot2": (True, 2), "cam1": (False, 1), "cam2": (False, 2)}  # (normalise?, radius x)

def smooth(depth, s):
    if not s:
        return depth
    out = depth.copy()
    for t, d in enumerate(depth):
        m = (d > 0).astype(np.float32)
        num, den = cv2.GaussianBlur(d * m, (0, 0), s), cv2.GaussianBlur(m, (0, 0), s)
        out[t] = np.where(m > 0, num / np.maximum(den, 1e-6), 0)
    return out

def extract(depth, height, g, theta=1.3, step=2, cand_step=4):
    cam = hopc.CAMERA["gesture"]; fx = float(cam["f"])
    depth = smooth(depth, g["smooth"])
    mask = (depth > 0).astype(np.uint8)
    X = hopc.pointcloud(depth, cam)
    T, H, W = depth.shape
    r = g["sigma"] * height
    zmed = float(np.median(depth[mask > 0]))
    stride = max(1, int(fx * r / zmed) // 7)
    grid = np.zeros_like(mask); grid[:, ::step, ::step] = 1
    tvu = np.ascontiguousarray(np.argwhere(mask & grid), np.int32)
    ev, vec, _ = _eigen(X, mask, fx, tvu, r, 2, stride, 10)
    out = {f"hol_{k}": hopc.holistic(tvu, ev, vec, depth.shape, mask, cells, th) for k, (cells, th) in HOL.items()}

    # STK detection on a coarser candidate grid (non-maximum suppression removes near neighbours anyway)
    cg = np.where((tvu[:, 1] % cand_step == 0) & (tvu[:, 2] % cand_step == 0))[0]
    evS, vecS, _ = _eigen(X, mask, fx, np.ascontiguousarray(tvu[cg]), r, 0, stride, 10)
    ok = hopc.unambiguous(evS, theta)
    cg, evS, vecS = cg[ok], evS[ok], vecS[ok]
    cand = np.ascontiguousarray(tvu[cg])
    n = len(cand)
    taus = np.zeros(n, np.int32); evT = np.zeros((n, 3), np.float32); vecT = np.zeros((n, 3, 3), np.float32)
    _lib.temporal_scale(_p(X), _p(mask), T, H, W, C.c_float(fx), n, _p(cand), C.c_float(r),
                        max(3, int(round(0.2 * T))), stride, 10, _p(taus), _p(evT), _p(vecT))
    ok = (taus > 0) & hopc.unambiguous(evT, theta)
    cand, taus, evT, vecT, evS, vecS = cand[ok], taus[ok], evT[ok], vecT[ok], evS[ok], vecS[ok]
    hS, hT = hopc.histograms(evS, vecS), hopc.histograms(evT, vecT)
    eta = 0.5 * ((hS - hT) ** 2 / np.where(hS + hT > 0, hS + hT, 1)).sum(1)
    xyz = X[cand[:, 0], cand[:, 1], cand[:, 2]]
    keep = hopc.nms(xyz, cand[:, 0], eta, 0.5 * r, 2, 400)
    stk = np.ascontiguousarray(cand[keep]); kt = np.ascontiguousarray(taus[keep]); n = len(keep)

    idx = np.full(mask.shape, -1, np.int32)
    idx[tvu[:, 0], tvu[:, 1], tvu[:, 2]] = np.arange(len(tvu), dtype=np.int32)
    for name, (rotate, mult) in LOC.items():
        R = np.ascontiguousarray(vecS[keep] if rotate else np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)), np.float32)
        rd = mult * r
        sd = step * max(1, int(fx * rd / zmed) // 7 // step)
        desc = np.zeros((n, 720), np.float32)
        _lib.local_descriptors(_p(X), _p(idx), T, H, W, C.c_float(fx), n, _p(stk), _p(kt), _p(R), C.c_float(rd),
                               _p(ev), _p(vec), _p(U), C.c_float(theta), sd, _p(desc))
        out[f"loc_{name}"] = desc.astype(np.float16)

    # STK positions inside the sequence's hand box, in [0,1): used by the space-time pyramid
    vs, us = np.where(mask.any((0, 2)))[0], np.where(mask.any((0, 1)))[0]
    out["pos"] = np.c_[(stk[:, 2] - us[0]) / (us[-1] - us[0] + 1), (stk[:, 1] - vs[0]) / (vs[-1] - vs[0] + 1),
                       stk[:, 0] / T].astype(np.float32)
    out["stkd"] = hopc.stk_distribution(xyz[keep], cand[keep, 0], eta[keep], theta)
    return out

def subject_scales(seqs):
    cam = hopc.CAMERA["gesture"]; per = {}
    for name, path, _, subj, _ in seqs:
        d = hopc.load_gesture(path)
        per.setdefault(subj, []).append(hopc.subject_height(hopc.pointcloud(d, cam), d > 0))
    return {s: float(np.median(v)) for s, v in per.items()}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--budget", type=float, default=1e9)
    a = ap.parse_args()
    seqs = hopc.list_sequences("gesture", a.data)
    t0, left = time.time(), 0
    scale = subject_scales(seqs)
    for tag, g in GEOMETRY.items():
        os.makedirs(os.path.join(a.out, tag), exist_ok=True)
        for name, path, _, subj, _ in seqs:
            dst = os.path.join(a.out, tag, name + ".npz")
            if os.path.exists(dst):
                continue
            if time.time() - t0 > a.budget:
                left += 1
                continue
            np.savez(dst + ".tmp.npz", **extract(hopc.load_gesture(path), scale[subj], g))
            os.replace(dst + ".tmp.npz", dst)
    print(f"total {len(seqs) * len(GEOMETRY)} remaining {left} elapsed {time.time() - t0:.0f}s")
