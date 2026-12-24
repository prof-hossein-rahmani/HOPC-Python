"""One K-means codebook per (geometry, local variant, held-out subject), learned on the other 9 subjects.
Stores each descriptor's 5 nearest words. Resumable."""
import argparse, os, time
import numpy as np
import hopc
from evaluate import kmeans

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("feat"); ap.add_argument("out")
ap.add_argument("--budget", type=float, default=1e9)
a = ap.parse_args()
seqs = hopc.list_sequences("gesture", a.data)
subj = np.array([s[3] for s in seqs])
os.makedirs(a.out, exist_ok=True)
t0, left = time.time(), 0
for tag in "ABC":
    for loc in ("rot1", "rot2", "cam1", "cam2"):
        todo = [s for s in range(1, 11) if not os.path.exists(f"{a.out}/{tag}_{loc}_{s}.npz")]
        if not todo:
            continue
        if time.time() - t0 > a.budget:
            left += len(todo); continue
        D = [np.load(f"{a.feat}/{tag}/{s[0]}.npz")[f"loc_{loc}"] for s in seqs]
        owner = np.repeat(np.arange(len(D)), [len(x) for x in D])
        D = np.concatenate(D).astype(np.float32)
        for s in todo:
            if time.time() - t0 > a.budget:
                left += 1; continue
            rng = np.random.default_rng(0)
            pool = np.where(subj[owner] != s)[0]
            C = kmeans(D[rng.choice(pool, 30000, replace=False)], 1500, 7, rng)
            c2 = (C * C).sum(1)
            nn = np.empty((len(D), 5), np.int16); d2 = np.empty((len(D), 5), np.float32)
            for i in range(0, len(D), 8000):
                x = D[i:i + 8000]
                d = (x * x).sum(1)[:, None] + c2 - 2 * x @ C.T
                top = np.argpartition(d, 5, axis=1)[:, :5]
                order = np.argsort(np.take_along_axis(d, top, 1), axis=1)
                top = np.take_along_axis(top, order, 1)
                nn[i:i + 8000] = top
                d2[i:i + 8000] = np.maximum(np.take_along_axis(d, top, 1), 0)
            np.savez(f"{a.out}/tmp.npz", nn=nn, d2=d2)
            os.replace(f"{a.out}/tmp.npz", f"{a.out}/{tag}_{loc}_{s}.npz")
print(f"remaining {left} elapsed {time.time() - t0:.0f}s")
