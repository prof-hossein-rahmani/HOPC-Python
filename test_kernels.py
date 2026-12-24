"""Checks the C++ kernels against a brute-force NumPy version of Eqs. 1-3, and rotation behaviour."""
import numpy as np, hopc

def brute(X, mask, t, v, u, r, tau):
    p = X[t, v, u].astype(float)
    Q = np.concatenate([X[s][mask[s] > 0] for s in range(max(0, t - tau), min(len(X), t + tau + 1))]).astype(float)
    o = Q[((Q - p) ** 2).sum(1) <= r * r] - p
    w, V = np.linalg.eigh(np.cov(o.T, bias=True))
    w, V = w[::-1], V[:, ::-1]
    d = o @ V
    S = (d * np.abs(d)).sum(0)
    V = V * np.where(S < 0, -1, 1)
    if np.linalg.det(V) < 0:
        V[:, np.argmin(np.abs(S))] *= -1
    return w, V.T, len(o)

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('depth_file', help='Path to a UWA3D II .mat sequence')
depth = hopc.load_uwa(parser.parse_args().depth_file)
cam = hopc.CAMERA['uwa']; X = hopc.pointcloud(depth, cam); mask = (depth > 0).astype(np.uint8)
rng = np.random.default_rng(0)
pts = np.argwhere(mask)
tvu = np.ascontiguousarray(pts[rng.choice(len(pts), 300, replace=False)], np.int32)
r = 120.0
ev, vec, cnt = hopc._eigen(X, mask, float(cam['f']), tvu, r, 2, 1, 10)   # stride 1 = exact neighbourhood
rel, dot, same = [], [], []
for i, (t, v, u) in enumerate(tvu):
    w, V, n = brute(X, mask, t, v, u, r, 2)
    same.append(n == cnt[i])
    rel.append(np.abs(w - ev[i]).max() / w[0])
    if w[0] > 1.3 * w[1] and w[1] > 1.3 * w[2]:
        dot.append((V * vec[i]).sum(1).min())
print(f'neighbour sets identical: {np.mean(same):.3f} | max rel. eigenvalue error: {max(rel):.2e}')
print(f'signed eigenvector agreement (min cos), unambiguous points: {np.min(dot):.5f}  n={len(dot)}')
assert np.mean(same) > 0.99 and max(rel) < 1e-2 and np.median(dot) > 0.999

U = hopc.dodecahedron()
G = U @ U.T
print('neighbour cosine', np.sort(G[0])[::-1][1:4], 'psi', hopc.PSI)
v = rng.normal(size=(100000, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
print('directions with an empty histogram:', (((v @ U.T) > hopc.PSI).sum(1) == 0).mean(),
      '| with the unnormalised vertices and printed psi:', (((v @ (U * 3 ** .5).T) > hopc.PHI + 1 / hopc.PHI).sum(1) == 0).mean())
