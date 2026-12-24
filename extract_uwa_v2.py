"""UWA3D v2 features (rotation-normalised local HOPC, three descriptor volumes). Resumable."""
import argparse, ctypes as C, json, os, time
import numpy as np
import hopc
from hopc import _p, _eigen, _lib, U

MULT = (1, 2, 3)   # descriptor radius as a multiple of the keypoint radius (1 = paper)

def extract(depth, height, sigma=0.10, theta=1.3, step=2, cand_step=4, stride=2):
    cam = hopc.CAMERA["uwa"]; fx = float(cam["f"])
    mask = (depth > 0).astype(np.uint8)
    X = hopc.pointcloud(depth, cam)
    T, H, W = depth.shape
    r = sigma * height
    grid = np.zeros_like(mask); grid[:, ::step, ::step] = 1
    tvu = np.ascontiguousarray(np.argwhere(mask & grid), np.int32)
    ev, vec, _ = _eigen(X, mask, fx, tvu, r, 2, stride, 10)
    out = {"hol_653p": hopc.holistic(tvu, ev, vec, depth.shape, mask, (6, 5, 3), theta),
           "hol_653": hopc.holistic(tvu, ev, vec, depth.shape, mask, (6, 5, 3), 0)}

    cg = np.where((tvu[:, 1] % cand_step == 0) & (tvu[:, 2] % cand_step == 0))[0]
    evS, vecS, _ = _eigen(X, mask, fx, np.ascontiguousarray(tvu[cg]), r, 0, stride, 10)
    ok = hopc.unambiguous(evS, theta)
    cg, evS, vecS = cg[ok], evS[ok], vecS[ok]
    cand = np.ascontiguousarray(tvu[cg]); n = len(cand)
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
    R = np.ascontiguousarray(vecS[keep], np.float32)
    for m in MULT:
        desc = np.zeros((n, 720), np.float32)
        # neighbours are sampled more coarsely in the larger volumes to keep the cost flat
        _lib.local_descriptors(_p(X), _p(idx), T, H, W, C.c_float(fx), n, _p(stk), _p(kt), _p(R), C.c_float(m * r),
                               _p(ev), _p(vec), _p(U), C.c_float(theta), step * m, _p(desc))
        out[f"loc_rot{m}"] = desc.astype(np.float16)
    out["t"] = (stk[:, 0] / T).astype(np.float32)   # for the temporal pyramid
    out["stkd"] = hopc.stk_distribution(xyz[keep], cand[keep, 0], eta[keep], theta)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--budget", type=float, default=1e9)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    seqs = hopc.list_sequences("uwa", a.data)
    t0, left, done = time.time(), 0, 0
    cache = os.path.join(a.out, "heights.json")
    if not os.path.exists(cache):
        json.dump(hopc.uwa_heights(seqs), open(cache, "w"))
    heights = json.load(open(cache))
    for name, path, *_ in seqs:
        dst = os.path.join(a.out, name + ".npz")
        if os.path.exists(dst):
            continue
        if time.time() - t0 > a.budget:
            left += 1
            continue
        np.savez(dst + ".tmp.npz", **extract(hopc.load_uwa(path), heights[name]))
        os.replace(dst + ".tmp.npz", dst); done += 1
    print(f"total {len(seqs)} done_now {done} remaining {left} elapsed {time.time() - t0:.0f}s")
