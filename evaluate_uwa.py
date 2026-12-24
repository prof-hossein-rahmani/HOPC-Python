"""UWA3D cross-view protocol. For each training pair, settings are chosen by training on one training
view and validating on the other (both directions); the two test views are never used. Resumable."""
import argparse, ctypes as C, itertools, json, os, subprocess, time
import numpy as np
from sklearn.svm import SVC
import hopc
from evaluate import f_score

here = os.path.dirname(os.path.abspath(__file__))
so = os.path.join(here, "libhik.so")
if not os.path.exists(so):
    subprocess.check_call(["g++", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", f"{here}/hik.cpp", "-o", so])
lib = C.CDLL(so)

def hik(A, B):
    A, B = np.ascontiguousarray(A, np.float32), np.ascontiguousarray(B, np.float32)
    K = np.empty((len(A), len(B)))
    p = lambda x: x.ctypes.data_as(C.c_void_p)
    lib.hik(p(A), p(B), len(A), len(B), A.shape[1], p(K))
    return K

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("feat"); ap.add_argument("codes"); ap.add_argument("out")
ap.add_argument("--budget", type=float, default=1e9)
a = ap.parse_args()
seqs = hopc.list_sequences("uwa", a.data); N = len(seqs)
y = np.array([s[2] for s in seqs]); view = np.array([s[4] for s in seqs])
os.makedirs(a.out, exist_ok=True)
Z = [np.load(f"{a.feat}/{s[0]}.npz") for s in seqs]
hol = {v: np.array([z[f"hol_{v}"] for z in Z]) for v in ("653p", "653")}
stkd = np.array([z["stkd"] for z in Z])
tpos = np.concatenate([z["t"] for z in Z])
owner = np.repeat(np.arange(N), [len(z["t"]) for z in Z])
del Z
CS = (1, 3, 10, 30, 100)
# K below is always (all sequences) x (training sequences); `col` maps a sequence to its column.
def predict(K, col, c, tr, te):
    m = SVC(C=c, kernel="precomputed").fit(K[np.ix_(tr, col[tr])], y[tr])
    return m.predict(K[np.ix_(te, col[tr])])

def inner(K, col, c, pair):
    i, j = np.where(view == pair[0])[0], np.where(view == pair[1])[0]
    return float(((predict(K, col, c, i, j) == y[j]).mean() + (predict(K, col, c, j, i) == y[i]).mean()) / 2)

def holistic_kernel(v, mode, train):
    F = hol[v]
    if mode == "lin":
        lo, hi = F[train].min(0), F[train].max(0)
        S = 2 * (F - lo) / np.where(hi > lo, hi - lo, 1) - 1
        S[:, hi <= lo] = 0
    else:
        S = np.sqrt(F); S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
    return (S @ S[train].T).astype(np.float64)

def bow(code, enc, pyr, train):
    nn, d2 = code["nn"], code["d2"].astype(np.float32)
    if enc == "hard":
        idx, w = nn[:, :1], np.ones((len(nn), 1), np.float32)
    else:
        w = np.exp(-(d2 - d2[:, :1]) / 0.2); w /= w.sum(1, keepdims=True); idx = nn
    cells = [(np.ones(len(owner), bool), 1.0)]
    if pyr:  # temporal thirds only: image-plane quadrants would not survive a change of view
        cells += [(np.minimum((tpos * 3).astype(int), 2) == k, 1 / 3) for k in range(3)]
    blocks = []
    for mask, weight in cells:
        H = np.zeros((N, 1500), np.float32)
        np.add.at(H, (owner[mask][:, None], idx[mask]), w[mask])
        blocks.append(H / np.maximum(H.sum(1, keepdims=True), 1e-9) * weight)
    H = np.hstack(blocks)
    return H[:, np.argsort(-f_score(H[train], y[train]))[: int(round(0.98 * H.shape[1]))]]

t0, left = time.time(), 0
for pair in itertools.combinations((1, 2, 3, 4), 2):
    tag = f"{pair[0]}{pair[1]}"
    dst = f"{a.out}/pair{tag}.json"
    if os.path.exists(dst):
        continue
    if time.time() - t0 > a.budget:
        left += 1; continue
    train = np.where(np.isin(view, pair))[0]
    col = np.full(N, -1); col[train] = np.arange(len(train))
    tests = [v for v in (1, 2, 3, 4) if v not in pair]
    res = {}

    def record(name, K, c, cfg, sc):
        out = {}
        for v in tests:
            te = np.where(view == v)[0]
            out[str(v)] = float((predict(K, col, c, train, te) == y[te]).mean())
        res[name] = dict(inner=sc, cfg=cfg, acc=out)

    def offer(best, key, K, cfg):
        for c in CS:
            sc = inner(K, col, c, pair)
            if key not in best or sc > best[key][0] + 1e-9:
                best[key] = (sc, K, c, cfg)

    best = {}
    for v, mode in itertools.product(("653p", "653"), ("lin", "sqrt")):
        K = holistic_kernel(v, mode, train)
        for c in ((2 ** -8, 2 ** -6, 2 ** -4) if mode == "lin" else CS):
            sc = inner(K, col, c, pair)
            if "h" not in best or sc > best["h"][0] + 1e-9:
                best["h"] = (sc, K, c, [v, mode, c])
    record("Holistic HOPC", best["h"][1], best["h"][2], best["h"][3], best["h"][0])

    Ks = hik(stkd, stkd[train])
    b = {}; offer(b, "s", Ks, [])
    record("STK-D", b["s"][1], b["s"][2], [b["s"][2]], b["s"][0])

    best = {}
    for loc in ("rot1", "rot2", "rot3"):
        code = np.load(f"{a.codes}/{loc}_{tag}.npz")
        for enc, pyr in itertools.product(("hard", "soft"), (0, 1)):
            H = bow(code, enc, pyr, train)
            KB = hik(H, H[train])
            for w in (0.0, 0.3, 1.0):
                K = KB + w * (1 + pyr) * Ks
                cfg = [loc, enc, pyr, w]
                offer(best, "stkd" if w > 0 else "local", K, cfg)
                if loc == "rot1" and enc == "hard" and not pyr and w in (0.0, 1.0):  # as in the paper
                    offer(best, "paper_stkd" if w else "paper_local", K, cfg)
    for key, name in [("local", "Local HOPC"), ("stkd", "Local HOPC+STK-D"),
                      ("paper_local", "Local HOPC (paper settings)"), ("paper_stkd", "Local HOPC+STK-D (paper settings)")]:
        sc, K, c, cfg = best[key]
        record(name, K, c, cfg + [c], sc)
    json.dump(res, open(dst, "w"))
    print(tag, {k: [round(100 * x, 1) for x in v["acc"].values()] for k, v in res.items()}, flush=True)
print(f"remaining {left} elapsed {time.time() - t0:.0f}s")

pairs = list(itertools.combinations((1, 2, 3, 4), 2))
if not left and all(os.path.exists(f"{a.out}/pair{p}{q}.json") for p, q in pairs):
    R = {f"{p}{q}": json.load(open(f"{a.out}/pair{p}{q}.json")) for p, q in pairs}
    paper = {"Holistic HOPC": "32.3 25.2 27.4 17.0 38.6 38.8 42.9 25.9 36.1 27.0 42.2 28.5 31.8",
             "STK-D": "32.8 25.1 38.7 22.7 23.7 23.4 29.0 19.2 27.9 28.0 24.5 30.1 27.1",
             "Local HOPC": "42.3 46.5 39.1 49.8 35.0 39.3 51.9 34.4 57.9 35.3 60.5 36.5 44.0",
             "Local HOPC+STK-D": "52.7 51.8 59.0 57.5 42.8 44.2 58.1 38.4 63.2 43.8 66.3 48.0 52.2"}
    lines = ["method," + ",".join(f"V{p}V{q}->V{v}" for p, q in pairs for v in (1, 2, 3, 4) if v not in (p, q)) + ",mean"]
    for name in next(iter(R.values())):
        vals = [100 * R[f"{p}{q}"][name]["acc"][str(v)] for p, q in pairs for v in (1, 2, 3, 4) if v not in (p, q)]
        lines.append(name + "," + ",".join(f"{x:.1f}" for x in vals) + f",{np.mean(vals):.1f}")
        if name in paper:
            lines.append(name + " [paper]," + paper[name].replace(" ", ","))
    open(f"{a.out}/uwa3d_results.csv", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    for k, v in R.items():
        print(k, {n: v[n]["cfg"] for n in ("Holistic HOPC", "Local HOPC+STK-D")})
