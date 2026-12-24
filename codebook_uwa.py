"""One codebook per (descriptor volume, training-view pair), learned on those two views only. Resumable."""
import argparse, itertools, os, time
import numpy as np
import hopc
from evaluate import kmeans

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("feat"); ap.add_argument("out"); ap.add_argument("--budget", type=float, default=1e9)
a = ap.parse_args()
seqs = hopc.list_sequences("uwa", a.data)
view = np.array([s[4] for s in seqs])
os.makedirs(a.out, exist_ok=True)
t0, left = time.time(), 0
for loc in ("rot1", "rot2", "rot3"):
    todo = [p for p in itertools.combinations((1, 2, 3, 4), 2) if not os.path.exists(f"{a.out}/{loc}_{p[0]}{p[1]}.npz")]
    if not todo:
        continue
    if time.time() - t0 > a.budget:
        left += len(todo); continue
    parts = [np.load(f"{a.feat}/{s[0]}.npz")[f"loc_{loc}"] for s in seqs]
    owner = np.repeat(np.arange(len(parts)), [len(x) for x in parts])
    D = np.concatenate(parts); del parts          # float16; converted in chunks to save memory
    for p in todo:
        if time.time() - t0 > a.budget:
            left += 1; continue
        rng = np.random.default_rng(0)
        pool = np.where(np.isin(view[owner], p))[0]
        C = kmeans(D[rng.choice(pool, 40000, replace=False)].astype(np.float32), 1500, 7, rng)
        c2 = (C * C).sum(1)
        nn = np.empty((len(D), 5), np.int16); d2 = np.empty((len(D), 5), np.float16)
        for i in range(0, len(D), 8000):
            x = D[i:i + 8000].astype(np.float32)
            d = (x * x).sum(1)[:, None] + c2 - 2 * x @ C.T
            top = np.argpartition(d, 5, axis=1)[:, :5]
            top = np.take_along_axis(top, np.argsort(np.take_along_axis(d, top, 1), axis=1), 1)
            nn[i:i + 8000] = top
            d2[i:i + 8000] = np.maximum(np.take_along_axis(d, top, 1), 0)
        np.savez(f"{a.out}/tmp.npz", nn=nn, d2=d2)
        os.replace(f"{a.out}/tmp.npz", f"{a.out}/{loc}_{p[0]}{p[1]}.npz")
        print(loc, p, f"{time.time() - t0:.0f}s", flush=True)
    del D
print(f"remaining {left} elapsed {time.time() - t0:.0f}s")
