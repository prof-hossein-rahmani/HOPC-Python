"""Nested leave-one-subject-out for MSRGesture3D. For each held-out subject, every choice (features,
encoding, C, fusion weight) is made by an inner leave-one-subject-out on the other 9. Resumable."""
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

def hik(F):
    F = np.ascontiguousarray(F, np.float32); K = np.empty((len(F), len(F)))
    p = lambda a: a.ctypes.data_as(C.c_void_p)
    lib.hik(p(F), p(F), len(F), len(F), F.shape[1], p(K))
    return K

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("feat"); ap.add_argument("codes"); ap.add_argument("out")
ap.add_argument("--budget", type=float, default=1e9)
a = ap.parse_args()
seqs = hopc.list_sequences("gesture", a.data)
N = len(seqs)
y = np.array([s[2] for s in seqs]); subj = np.array([s[3] for s in seqs])
os.makedirs(a.out, exist_ok=True)
GEOM, LOCS = "ABC", ("rot1", "rot2", "cam1", "cam2")
hol, pos, stkd, owner = {}, {}, {}, {}
for g in GEOM:
    Z = [np.load(f"{a.feat}/{g}/{s[0]}.npz") for s in seqs]
    for v in ("653p", "653", "655p", "655"):
        hol[g, v] = np.array([z[f"hol_{v}"] for z in Z])
    pos[g] = np.concatenate([z["pos"] for z in Z])
    owner[g] = np.repeat(np.arange(N), [len(z["pos"]) for z in Z])
    stkd[g] = np.array([z["stkd"] for z in Z])
skd_K = {g: hik(stkd[g]) for g in GEOM}

def inner_score(K, c, tr):
    """Inner leave-one-subject-out accuracy over the training subjects only."""
    ok = 0
    for s in np.unique(subj[tr]):
        i, j = tr[subj[tr] != s], tr[subj[tr] == s]
        m = SVC(C=c, kernel="precomputed").fit(K[np.ix_(i, i)], y[i])
        ok += (m.predict(K[np.ix_(j, i)]) == y[j]).sum()
    return ok / len(tr)

def test_pred(K, c, tr, te):
    return SVC(C=c, kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr]).predict(K[np.ix_(te, tr)])

def holistic_kernel(g, v, mode, tr):
    F = hol[g, v]
    if mode == "lin":  # authors' [-1,1] scaling, fitted on training subjects
        lo, hi = F[tr].min(0), F[tr].max(0)
        S = 2 * (F - lo) / np.where(hi > lo, hi - lo, 1) - 1
        S[:, hi <= lo] = 0
    else:              # square-root (Hellinger) normalisation
        S = np.sqrt(F); S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-9)
    return (S @ S.T).astype(np.float64)

def bow(g, code, enc, pyr, tr):
    nn, d2 = code["nn"], code["d2"]
    own, p = owner[g], pos[g]
    if enc == "hard":
        idx, w = nn[:, :1], np.ones((len(nn), 1), np.float32)
    else:              # soft assignment to the 5 nearest words
        w = np.exp(-(d2 - d2[:, :1]) / (2 * 0.1))
        w /= w.sum(1, keepdims=True); idx = nn
    cells = [(np.ones(len(own), bool), 1.0)]
    if pyr:            # 3 temporal thirds and 2x2 spatial quadrants
        cells += [((p[:, 2] * 3).astype(int) == k, 1 / 3) for k in range(3)]
        cells += [(((p[:, 0] >= .5) == i) & ((p[:, 1] >= .5) == j), 1 / 4) for i in (0, 1) for j in (0, 1)]
    blocks = []
    for mask, weight in cells:
        H = np.zeros((N, 1500), np.float32)
        np.add.at(H, (own[mask][:, None], idx[mask]), w[mask])
        blocks.append(H / np.maximum(H.sum(1, keepdims=True), 1e-9) * weight)
    H = np.hstack(blocks)
    sel = np.argsort(-f_score(H[tr], y[tr]))[: int(round(0.98 * H.shape[1]))]  # paper Eq. 16
    return H[:, sel]

t0, left = time.time(), 0
for s in range(1, 11):
    tr, te = np.where(subj != s)[0], np.where(subj == s)[0]
    # ---- holistic candidates
    dst = f"{a.out}/hol_{s}.json"
    if not os.path.exists(dst):
        if time.time() - t0 > a.budget:
            left += 1; continue
        best = (-1,)
        for g, v, mode in itertools.product(GEOM, ("653p", "653", "655p", "655"), ("lin", "sqrt")):
            K = holistic_kernel(g, v, mode, tr)
            for c in ((2 ** -8, 2 ** -6, 2 ** -4) if mode == "lin" else (1, 10, 100)):
                sc = inner_score(K, c, tr)
                if sc > best[0] + 1e-9:
                    best = (sc, g, v, mode, c)
        sc, g, v, mode, c = best
        json.dump(dict(inner=sc, cfg=[g, v, mode, c], pred=test_pred(holistic_kernel(g, v, mode, tr), c, tr, te).tolist()), open(dst, "w"))
        print(s, "hol", best, flush=True)
    # ---- local candidates, one file per (geometry, variant)
    for g, loc in itertools.product(GEOM, LOCS):
        dst = f"{a.out}/loc_{g}_{loc}_{s}.json"
        if os.path.exists(dst):
            continue
        if time.time() - t0 > a.budget:
            left += 1; continue
        code = np.load(f"{a.codes}/{g}_{loc}_{s}.npz")
        res = {}
        for enc, pyr in itertools.product(("hard", "soft"), (0, 1)):
            KB = hik(bow(g, code, enc, pyr, tr))
            for w in (0.0, 0.3, 1.0):
                K = KB + w * (1 + 2 * pyr) * skd_K[g]   # keep STK-D's relative weight when the pyramid is on
                sc, c = max(((inner_score(K, c, tr), c) for c in (1, 3, 10, 100)), key=lambda t: (t[0], -t[1]))
                res[f"{enc}|{pyr}|{w}"] = dict(inner=sc, C=c, pred=test_pred(K, c, tr, te).tolist())
        json.dump(res, open(dst, "w"))
    # ---- STK-D alone
    dst = f"{a.out}/stkd_{s}.json"
    if not os.path.exists(dst) and time.time() - t0 <= a.budget:
        sc, g, c = max(((inner_score(skd_K[g], c, tr), g, c) for g in GEOM for c in (1, 3, 10, 30, 100)), key=lambda t: t[0])
        json.dump(dict(inner=sc, cfg=[g, c], pred=test_pred(skd_K[g], c, tr, te).tolist()), open(dst, "w"))
# ---- fusion of the two kernels each fold selected (my addition, not in the paper)
def best_local(s, want_stkd):
    best = (-1,)
    for g, loc in itertools.product(GEOM, LOCS):
        for key, v in json.load(open(f"{a.out}/loc_{g}_{loc}_{s}.json")).items():
            enc, pyr, w = key.split("|")
            if (float(w) > 0) == want_stkd and v["inner"] > best[0] + 1e-9:
                best = (v["inner"], g, loc, enc, int(pyr), float(w), v["C"], v["pred"])
    return best

for s in range(1, 11):
    dst = f"{a.out}/fus_{s}.json"
    if left or os.path.exists(dst) or time.time() - t0 > a.budget:
        continue
    tr, te = np.where(subj != s)[0], np.where(subj == s)[0]
    hg, hv, mode, _ = json.load(open(f"{a.out}/hol_{s}.json"))["cfg"]
    _, g, loc, enc, pyr, w, _, _ = best_local(s, True)
    Kh = holistic_kernel(hg, hv, mode, tr)
    Kl = hik(bow(g, np.load(f"{a.codes}/{g}_{loc}_{s}.npz"), enc, pyr, tr)) + w * (1 + 2 * pyr) * skd_K[g]
    Kh, Kl = Kh / Kh.diagonal()[tr].mean(), Kl / Kl.diagonal()[tr].mean()
    sc, al, c = max(((inner_score(al * Kh + (1 - al) * Kl, c, tr), al, c)
                     for al in (1.0, 0.75, 0.5, 0.25, 0.0) for c in (1, 3, 10, 30, 100)), key=lambda t: t[0])
    json.dump(dict(inner=sc, alpha=al, C=c, pred=test_pred(al * Kh + (1 - al) * Kl, c, tr, te).tolist()), open(dst, "w"))
print(f"remaining {left} elapsed {time.time() - t0:.0f}s")

if not left and all(os.path.exists(f"{a.out}/fus_{s}.json") for s in range(1, 11)):
    def acc(preds):
        per = [100 * np.mean(np.array(p) == y[subj == s]) for s, p in zip(range(1, 11), preds)]
        return round(float(np.mean(per)), 1), [round(float(x), 1) for x in per]
    load = lambda n: [json.load(open(f"{a.out}/{n}_{s}.json"))["pred"] for s in range(1, 11)]
    table = {"Holistic HOPC": acc(load("hol")), "STK-D": acc(load("stkd")),
             "Local HOPC": acc([best_local(s, False)[-1] for s in range(1, 11)]),
             "Local HOPC+STK-D": acc([best_local(s, True)[-1] for s in range(1, 11)]),
             "Fusion": acc(load("fus"))}
    print("NESTED (settings chosen on training subjects only)")
    for k, v in table.items():
        print(f"  {k:18s} {v[0]:5.1f}  per subject {v[1]}")
    sel = [dict(subject=s, holistic=json.load(open(f"{a.out}/hol_{s}.json"))["cfg"], local_stkd=best_local(s, True)[1:7],
                alpha=json.load(open(f"{a.out}/fus_{s}.json"))["alpha"]) for s in range(1, 11)]
    for r in sel:
        print(" ", r)
    json.dump(dict(nested=table, selected=sel), open(f"{a.out}/summary.json", "w"), indent=1)
