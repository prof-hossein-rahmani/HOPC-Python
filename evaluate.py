"""Classification protocols of the paper. Everything that is fitted (scaling, codebook,
feature selection, SVM C) sees training data only. Re-run until it prints 'remaining 0'."""
import argparse
import itertools
import json
import os
import time

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC, LinearSVC

import hopc


def splits(dataset, subj, view):
    if dataset == "gesture":  # leave-one-subject-out
        for s in np.unique(subj):
            yield f"subject{s:02d}", subj != s, subj == s
    else:  # train on two views, test on each of the other two
        for a, b in itertools.combinations([1, 2, 3, 4], 2):
            for t in sorted({1, 2, 3, 4} - {a, b}):
                yield f"train{a}{b}_test{t}", np.isin(view, [a, b]), view == t


def nearest(X, C, chunk=8000):
    c2 = (C * C).sum(1)
    out = np.empty(len(X), np.int32)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk].astype(np.float32)
        out[i:i + chunk] = np.argmin(c2 - 2 * (x @ C.T), axis=1)
    return out


def kmeans(X, k, iters, rng):
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        lab = nearest(X, C)
        n = np.bincount(lab, minlength=k)
        order = np.argsort(lab, kind="stable")
        start = np.r_[0, np.cumsum(n)[:-1]]
        used = n > 0
        C[used] = np.add.reduceat(X[order], start[used], axis=0) / n[used, None]
        if (~used).any():
            C[~used] = X[rng.choice(len(X), (~used).sum(), replace=False)]
    return C


def f_score(H, y):  # Eq. 16
    mean = H.mean(0)
    num = den = 0
    for c in np.unique(y):
        x = H[y == c]
        num = num + (x.mean(0) - mean) ** 2
        den = den + x.var(0, ddof=1)
    return num / (den + 1e-12)


def hik(A, B):
    K = np.empty((len(A), len(B)))
    for i in range(0, len(A), 64):
        K[i:i + 64] = np.minimum(A[i:i + 64, None, :], B[None]).sum(2)
    return K


def hik_svm(F, y, groups, tr, te):
    K = hik(F, F[tr])
    Ktr, ytr, g = K[tr], y[tr], groups[tr]
    best = (-1, None)
    for C in (0.3, 1, 3, 10, 30, 100):
        acc = np.mean([(SVC(C=C, kernel="precomputed").fit(Ktr[np.ix_(i, i)], ytr[i])
                        .predict(Ktr[np.ix_(j, i)]) == ytr[j]).mean()
                       for i, j in GroupKFold(5).split(Ktr, ytr, g)])
        if acc > best[0] + 1e-9:
            best = (acc, C)
    return SVC(C=best[1], kernel="precomputed").fit(Ktr, ytr).predict(K[te])


def linear_svm(F, y, tr, te):  # authors' setting: [-1,1] scaling, L2-loss SVM, C = 2^-6
    lo, hi = F[tr].min(0), F[tr].max(0)
    S = 2 * (F - lo) / np.where(hi > lo, hi - lo, 1) - 1
    S[:, hi <= lo] = 0
    return LinearSVC(C=2 ** -6, dual=True, max_iter=20000).fit(S[tr], y[tr]).predict(S[te])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["gesture", "uwa"])
    ap.add_argument("data")
    ap.add_argument("feat")
    ap.add_argument("results")
    ap.add_argument("--holistic-only", action="store_true")
    ap.add_argument("--k", type=int, default=1500)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--sample", type=int, default=60000, help="descriptors used to learn the codebook")
    ap.add_argument("--budget", type=float, default=1e9)
    a = ap.parse_args()

    seqs = hopc.list_sequences(a.dataset, a.data)
    y = np.array([s[2] for s in seqs])
    subj = np.array([s[3] for s in seqs])
    view = np.array([s[4] for s in seqs])
    hol, local, stkd = [], [], []
    for name, *_ in seqs:
        z = np.load(os.path.join(a.feat, name + ".npz"))
        hol.append(z["holistic"])
        if not a.holistic_only:
            local.append(z["local"])
            stkd.append(z["stkd"])
    hol = np.array(hol)
    if not a.holistic_only:
        stkd = np.array(stkd)
        counts = np.array([len(x) for x in local])
        owner = np.repeat(np.arange(len(seqs)), counts)
        local = np.concatenate(local)  # float16 keeps memory small

    os.makedirs(a.results, exist_ok=True)
    t0, left, cache = time.time(), 0, {}
    for name, tr, te in splits(a.dataset, subj, view):
        dst = os.path.join(a.results, name + ".json")
        if os.path.exists(dst):
            continue
        if time.time() - t0 > a.budget:
            left += 1
            continue
        pred = {"Holistic HOPC": linear_svm(hol, y, tr, te)}
        if not a.holistic_only:
            key = tr.tobytes()
            code = os.path.join(a.results, "codebook_" + name.split("_test")[0] + ".npy")
            if key not in cache:
                if os.path.exists(code):
                    lab = np.load(code)
                else:
                    rng = np.random.default_rng(0)
                    pool = np.where(tr[owner])[0]
                    pick = rng.choice(pool, min(a.sample, len(pool)), replace=False)
                    C = kmeans(local[pick].astype(np.float32), a.k, a.iters, rng)
                    lab = nearest(local, C)
                    np.save(code, lab)
                H = np.zeros((len(seqs), a.k), np.float32)
                np.add.at(H, (owner, lab), 1)
                H /= np.maximum(H.sum(1, keepdims=True), 1)
                sel = np.argsort(-f_score(H[tr], y[tr]))[: int(round(0.98 * a.k))]
                cache = {key: H[:, sel]}
            H = cache[key]
            pred["STK-D"] = hik_svm(stkd, y, subj, tr, te)
            pred["Local HOPC"] = hik_svm(H, y, subj, tr, te)
            pred["Local HOPC+STK-D"] = hik_svm(np.hstack([H, stkd]), y, subj, tr, te)
        res = {m: dict(acc=float((p == y[te]).mean()), true=y[te].tolist(), pred=p.tolist()) for m, p in pred.items()}
        json.dump(res, open(dst, "w"))
        print(name, " ".join(f"{m}={r['acc'] * 100:.1f}" for m, r in res.items()), flush=True)
    print(f"remaining {left} elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
