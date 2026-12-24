"""HOPC pipeline (Rahmani et al., TPAMI 2016): loaders, Holistic HOPC, STKs, Local HOPC, STK-D."""
import ctypes as C
import glob
import itertools
import os
import re
import subprocess

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PHI = (1 + 5 ** 0.5) / 2
PSI = 5 ** 0.5 / 3  # Eq. 5 with UNIT vertices (the printed phi + 1/phi would zero every bin)

_so = os.path.join(HERE, "libhopc.so")
_src = os.path.join(HERE, "hopc_kernels.cpp")
if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(_src):
    subprocess.check_call(["g++", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", _src, "-o", _so])
_lib = C.CDLL(_so)

DEFAULTS = dict(
    theta=1.3,      # theta_STK = theta_l = theta_g (paper Table 2)
    n_stk=400,      # n_k
    cells=(6, 5, 3),  # holistic: vertical x horizontal x temporal
    tau=2,          # constant temporal scale for dense HOPC (value used in the authors' code)
    step=2,         # evaluate every `step`-th pixel in u and v (speed; not in the paper)
    min_pts=10,     # smallest usable support volume (not in the paper)
    tau_nms=2,      # tau' of non-maximum suppression (value not given in the paper)
)


def dodecahedron():
    v = list(itertools.product([-1, 1], repeat=3))
    for a, b in itertools.product([-1, 1], repeat=2):
        v += [(0, a / PHI, b * PHI), (a / PHI, b * PHI, 0), (a * PHI, 0, b / PHI)]
    U = np.array(v, np.float32)
    return U / np.linalg.norm(U, axis=1, keepdims=True)


def cell120():
    """600 vertices of the 120-cell (paper Table 1)."""
    p, s5 = PHI, 5 ** 0.5
    groups = [((0, 0, 2, 2), False), ((1, 1, 1, s5), False), ((p ** -2, p, p, p), False),
              ((1 / p, 1 / p, 1 / p, p ** 2), False), ((0, p ** -2, 1, p ** 2), True),
              ((0, 1 / p, p, s5), True), ((1 / p, 1, p, 2), True)]
    even = [q for q in itertools.permutations(range(4))
            if sum(q[i] > q[j] for i in range(4) for j in range(i + 1, 4)) % 2 == 0]
    out = set()
    for base, only_even in groups:
        for perm in (even if only_even else itertools.permutations(range(4))):
            x = [base[i] for i in perm]
            for sg in itertools.product([-1, 1], repeat=4):
                out.add(tuple(round(a * b, 9) + 0.0 for a, b in zip(x, sg)))
    V = np.array(sorted(out), np.float64)
    assert len(V) == 600
    return V


U = dodecahedron()
V600 = cell120()


# ---------------------------------------------------------------- data
def load_uwa(path):
    with h5py.File(path, "r") as f:
        return np.ascontiguousarray(f["curFrame"][()].transpose(0, 2, 1), np.float32)


def load_gesture(path):
    with h5py.File(path, "r") as f:
        d = f["depth_part"]
        if d.ndim != 3:
            return None  # 3 files of subject 8 are empty
        return np.ascontiguousarray(d[()].transpose(0, 2, 1), np.float32)


def list_sequences(dataset, root):
    """Return (name, path, label, subject, view) tuples."""
    out = []
    if dataset == "uwa":
        for p in sorted(glob.glob(os.path.join(root, "*.mat"))):
            a, s, v = map(int, re.findall(r"a(\d+)_s(\d+)_v(\d+)", os.path.basename(p))[0])
            out.append((os.path.basename(p)[:-4], p, a - 1, s, v))
    else:
        for p in sorted(glob.glob(os.path.join(root, "*.mat"))):
            s, k = map(int, re.findall(r"sub_depth_(\d+)_(\d+)", os.path.basename(p))[0])
            with h5py.File(p, "r") as f:
                if f["depth_part"].ndim != 3:
                    continue
            out.append((os.path.basename(p)[:-4], p, (k - 1) // 3, s, 0))
    return out


# Intrinsics: UWA3D = 320x240 Kinect (58.5 deg horizontal FOV), depth in mm.
# MSRGesture3D ships no calibration; f = 580 px (640x480 Kinect) and depth in cm are ASSUMED.
CAMERA = {"uwa": dict(f=160 / np.tan(np.radians(58.5 / 2)), centre=(160.0, 120.0), sigma=0.10, stride=2),
          "gesture": dict(f=580.0, centre=None, sigma=0.20)}


def pointcloud(depth, cam):
    T, H, W = depth.shape
    cx, cy = cam["centre"] or (W / 2, H / 2)
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    f = np.float32(cam["f"])
    X = np.empty((T, H, W, 3), np.float32)
    X[..., 0] = (u - cx) / f * depth
    X[..., 1] = (v - cy) / f * depth
    X[..., 2] = depth
    return X


def subject_height(X, mask):
    h = [np.percentile(X[t, ..., 1][mask[t]], 99) - np.percentile(X[t, ..., 1][mask[t]], 1)
         for t in range(len(X)) if mask[t].sum() > 20]
    return float(np.median(h))


# ---------------------------------------------------------------- kernel wrappers
def _p(a):
    return a.ctypes.data_as(C.c_void_p)


def _eigen(X, mask, fx, tvu, r, tau, stride, min_pts):
    T, H, W = mask.shape
    n = len(tvu)
    ev = np.zeros((n, 3), np.float32)
    vec = np.zeros((n, 3, 3), np.float32)
    cnt = np.zeros(n, np.int32)
    _lib.point_eigen(_p(X), _p(mask), T, H, W, C.c_float(fx), n, _p(tvu), C.c_float(r), tau,
                     stride, min_pts, _p(ev), _p(vec), _p(cnt))
    return ev, vec, cnt


def unambiguous(ev, theta):
    return (ev[:, 0] > 0) & (ev[:, 0] > theta * ev[:, 1]) & (ev[:, 1] > theta * ev[:, 2])


def histograms(ev, vec):
    """h_p of Eqs. 4-7 for many points: (N,3) eigenvalues, (N,3,3) eigenvectors -> (N,60)."""
    b = np.maximum(vec.reshape(-1, 3) @ U.T - np.float32(PSI), 0).reshape(len(ev), 3, 20)
    n = np.sqrt((b * b).sum(2, keepdims=True))
    return (b / np.where(n > 0, n, 1) * ev[:, :, None]).reshape(len(ev), 60).astype(np.float32)


def holistic(tvu, ev, vec, shape, mask, cells, theta):
    h = histograms(ev, vec)
    if theta:  # ambiguity rules of Section 5
        d12 = ev[:, 0] > theta * ev[:, 1]
        d23 = ev[:, 1] > theta * ev[:, 2]
        h[:, 0:20] *= d12[:, None]
        h[:, 20:40] *= (d12 & d23)[:, None]
        h[:, 40:60] *= d23[:, None]
    T = shape[0]
    ny, nx, nt = cells
    vs = np.where(mask.any((0, 2)))[0]
    us = np.where(mask.any((0, 1)))[0]
    cy = np.clip((tvu[:, 1] - vs[0]) * ny // (vs[-1] - vs[0] + 1), 0, ny - 1)
    cx = np.clip((tvu[:, 2] - us[0]) * nx // (us[-1] - us[0] + 1), 0, nx - 1)
    ct = np.clip(tvu[:, 0] * nt // T, 0, nt - 1)
    cell = (cy * nx + cx) * nt + ct
    D = np.zeros((ny * nx * nt, 60))
    np.add.at(D, cell, h)  # Eq. 13
    n = np.linalg.norm(D, axis=1, keepdims=True)
    return (D / np.where(n > 0, n, 1)).astype(np.float32).ravel()  # Eq. 14


def nms(xyz, t, quality, r_nms, tau_nms, n_max):
    keep = []
    kx = np.empty((n_max, 3), np.float32)
    kt = np.empty(n_max, np.int32)
    for i in np.argsort(-quality, kind="stable"):
        m = len(keep)
        if m == n_max:
            break
        if m and np.any((((kx[:m] - xyz[i]) ** 2).sum(1) < r_nms ** 2) & (np.abs(kt[:m] - t[i]) <= tau_nms)):
            continue
        kx[m], kt[m] = xyz[i], t[i]
        keep.append(i)
    return np.array(keep, np.int64)


def stk_distribution(xyz, t, quality, theta):
    """Section 6.3. xyz is scaled isotropically: per-axis unit variance, as printed, is not rotation invariant."""
    D = np.zeros(600, np.float32)
    if len(t) < 8:
        return D
    order = np.argsort(-quality)
    P = xyz[order].astype(np.float64)
    tt = t[order].astype(np.float64)
    Pc = P - P.mean(0)
    Pc /= np.sqrt((Pc ** 2).sum(1).mean()) + 1e-12
    tn = (tt - tt.mean()) / (tt.std() + 1e-12)
    m_k = max(1, int(round(0.05 * len(tt))))
    n = len(tt)
    while True:
        Q = Pc[:n] - Pc[:n].mean(0)
        w, V = np.linalg.eigh(Q.T @ Q / n)
        w, V = w[::-1], V[:, ::-1]
        if (w[0] > theta * w[1] and w[1] > theta * w[2]) or n - m_k < max(8, len(tt) // 2):
            break
        n -= m_k  # drop the lowest-quality STKs and retry
    o = Q @ V
    S = (o * np.abs(o)).sum(0)  # Eq. 3 applied to the global frame as well
    V = V * np.where(S < 0, -1, 1)
    if np.linalg.det(V) < 0:
        V[:, np.argmin(np.abs(S))] *= -1
    P4 = np.c_[Pc @ V, tn]
    np.add.at(D, np.argmax(P4 @ V600.T, axis=1), 1)
    return D / D.sum()


# ---------------------------------------------------------------- per sequence
def extract(depth, dataset, want=("holistic", "local"), sigma=None, height=None, **over):
    p = dict(DEFAULTS, **over)
    cam = CAMERA[dataset]
    mask = (depth > 0).astype(np.uint8)
    X = pointcloud(depth, cam)
    fx = float(cam["f"])
    T, H, W = depth.shape
    r = (sigma or cam["sigma"]) * (height or subject_height(X, mask.astype(bool)))
    zmed = float(np.median(depth[mask > 0]))
    stride = cam.get("stride") or max(1, int(fx * r / zmed) // 8)

    grid = np.zeros_like(mask)
    grid[:, ::p["step"], ::p["step"]] = 1
    tvu = np.ascontiguousarray(np.argwhere(mask & grid), np.int32)
    ev, vec, cnt = _eigen(X, mask, fx, tvu, r, p["tau"], stride, p["min_pts"])
    out = {}
    if "holistic" in want:
        out["holistic"] = holistic(tvu, ev, vec, depth.shape, mask, p["cells"], p["theta"])
    if "local" not in want:
        return out

    # STK detection (Section 4) with automatic temporal scale (Section 7.2)
    evS, vecS, _ = _eigen(X, mask, fx, tvu, r, 0, stride, p["min_pts"])
    c = np.where(unambiguous(evS, p["theta"]))[0]
    cand = np.ascontiguousarray(tvu[c])
    tau_m = max(3, int(round(0.2 * T)))
    taus = np.zeros(len(c), np.int32)
    evT = np.zeros((len(c), 3), np.float32)
    vecT = np.zeros((len(c), 3, 3), np.float32)
    _lib.temporal_scale(_p(X), _p(mask), T, H, W, C.c_float(fx), len(c), _p(cand), C.c_float(r),
                        tau_m, stride, p["min_pts"], _p(taus), _p(evT), _p(vecT))
    ok = (taus > 0) & unambiguous(evT, p["theta"])
    c, cand, taus, evT, vecT = c[ok], np.ascontiguousarray(cand[ok]), taus[ok], evT[ok], vecT[ok]
    hS = histograms(evS[c], vecS[c])
    hT = histograms(evT, vecT)
    den = hS + hT
    eta = 0.5 * ((hS - hT) ** 2 / np.where(den > 0, den, 1)).sum(1)  # Eq. 10
    xyz = X[cand[:, 0], cand[:, 1], cand[:, 2]]
    keep = nms(xyz, cand[:, 0], eta, 0.5 * r, p["tau_nms"], p["n_stk"])

    n = len(keep)
    desc = np.zeros((n, 720), np.float32)
    if n:
        idx = np.full(mask.shape, -1, np.int32)
        idx[tvu[:, 0], tvu[:, 1], tvu[:, 2]] = np.arange(len(tvu), dtype=np.int32)
        stk = np.ascontiguousarray(cand[keep])
        kt = np.ascontiguousarray(taus[keep])
        R = np.ascontiguousarray(vecS[c[keep]], np.float32)  # rows = v1,v2,v3 -> R = V_S^T (Eq. 12)
        _lib.local_descriptors(_p(X), _p(idx), T, H, W, C.c_float(fx), n, _p(stk), _p(kt), _p(R),
                               C.c_float(r), _p(ev), _p(vec), _p(U), C.c_float(p["theta"]),
                               p["step"] * max(1, stride // p["step"]), _p(desc))
    out["local"] = desc.astype(np.float16)
    out["stkd"] = stk_distribution(xyz[keep], cand[keep, 0], eta[keep], p["theta"])
    return out


def uwa_heights(seqs):
    """Subject height per (subject, camera): median over that subject's sequences (depth only, no labels).
    A single sitting or lying sequence would otherwise shrink the support radius several-fold."""
    per = {}
    for name, path, _, subj, view in seqs:
        d = load_uwa(path)
        per.setdefault((subj, view), []).append((name, subject_height(pointcloud(d, CAMERA["uwa"]), d > 0)))
    out = {}
    for v in per.values():
        med = float(np.median([h for _, h in v]))
        out.update({name: med for name, _ in v})
    return out
