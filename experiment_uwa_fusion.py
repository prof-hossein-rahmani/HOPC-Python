import argparse
import csv
import ctypes as C
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

import hopc
from evaluate import f_score


RADII = ("R05", "R10", "R15", "R20")
VIEWS = (1, 2, 3, 4)

MULTI = (
    ("R05", "R10"),
    ("R10", "R15"),
    ("R10", "R20"),
    ("R15", "R20"),
    ("R10", "R15", "R20"),
    RADII,
)

GROUPS = tuple((r,) for r in RADII) + MULTI

CS = (1, 3, 10, 30, 100)
WEIGHTS = (0.1, 0.3, 0.5, 1.0, 2.0, 3.0)

ROOT = Path("uwa_radius_experiments")
OUT = Path("results_u_fusion")

lib = C.CDLL(str(Path("libhik.so").resolve()))


def hik(A, B):

    A = np.ascontiguousarray(A, np.float32)
    B = np.ascontiguousarray(B, np.float32)

    K = np.empty((len(A), len(B)))

    p = lambda x: x.ctypes.data_as(C.c_void_p)

    lib.hik(
        p(A), p(B),
        len(A), len(B), A.shape[1], p(K)
    )

    assert np.isfinite(K).all()

    return K


def paths(radius):

    if radius == "R10":
        return Path("feat_u"), Path("codes_u")

    return (
        ROOT / radius / "features",
        ROOT / radius / "codes"
    )


def load_features(radius, seqs):

    feat, _ = paths(radius)

    stkd = []
    times = []
    counts = []

    for s in seqs:

        with np.load(feat / (s[0] + ".npz")) as z:

            stkd.append(z["stkd"])
            times.append(z["t"])
            counts.append(len(z["t"]))

    return {
        "stkd": np.array(stkd),
        "tpos": np.concatenate(times),
        "owner": np.repeat(
            np.arange(len(seqs)), counts
        ),
    }


def bow(code, enc, pyr, train, y, F):

    nn = code["nn"]
    d2 = code["d2"].astype(np.float32)

    owner = F["owner"]
    tpos = F["tpos"]

    N = len(y)

    assert len(nn) == len(owner)

    if enc == "hard":

        idx = nn[:, :1]
        w = np.ones((len(nn), 1), np.float32)

    else:

        idx = nn
        w = np.exp(-(d2 - d2[:, :1]) / 0.2)
        w /= w.sum(1, keepdims=True)

    cells = [(np.ones(len(owner), bool), 1.0)]

    if pyr:

        cells += [
            (
                np.minimum(
                    (tpos * 3).astype(int), 2
                ) == k,
                1 / 3
            )
            for k in range(3)
        ]

    blocks = []

    for mask, weight in cells:

        H = np.zeros((N, 1500), np.float32)

        np.add.at(
            H,
            (owner[mask][:, None], idx[mask]),
            w[mask]
        )

        H /= np.maximum(
            H.sum(1, keepdims=True), 1e-9
        )

        blocks.append(H * weight)

    H = np.hstack(blocks)

    selected = np.argsort(
        -f_score(H[train], y[train])
    )[:int(round(0.98 * H.shape[1]))]

    return H[:, selected]


def predict(K, col, c, tr, te, y):

    model = SVC(
        C=c,
        kernel="precomputed"
    )

    model.fit(
        K[np.ix_(tr, col[tr])],
        y[tr]
    )

    return model.predict(
        K[np.ix_(te, col[tr])]
    )


def inner(K, col, c, pair, y, view):

    i = np.where(view == pair[0])[0]
    j = np.where(view == pair[1])[0]

    a = (
        predict(K, col, c, i, j, y) == y[j]
    ).mean()

    b = (
        predict(K, col, c, j, i, y) == y[i]
    ).mean()

    return float((a + b) / 2)


def tune(K, col, pair, y, view):

    best = None

    for c in CS:

        score = inner(
            K, col, c, pair, y, view
        )

        if best is None or score > best[0] + 1e-9:
            best = (score, c)

    return best


def normalise(K, train):

    # Mean training-kernel diagonal.
    # No held-out test data used.

    scale = np.mean(
        np.diag(K[train])
    )

    return K / max(float(scale), 1e-12)


def group_name(group):

    return "+".join(group)


def group_kernel(kernels, group, train, norm):

    parts = []

    for radius in group:

        K = kernels[radius]

        if norm:
            K = normalise(K, train)

        parts.append(K)

    return sum(parts) / len(parts)


def evaluate_pair(pair, seqs, F, y, view):

    start = time.time()

    tag = f"{pair[0]}{pair[1]}"

    train = np.where(
        np.isin(view, pair)
    )[0]

    col = np.full(len(y), -1)
    col[train] = np.arange(len(train))

    tests = [v for v in VIEWS if v not in pair]

    local = {}
    stkd = {}
    local_cfg = {}
    best_same_radius = {}

    def record(K, c, score, cfg):

        acc = {}

        for v in tests:

            te = np.where(view == v)[0]

            acc[str(v)] = float(
                (
                    predict(K, col, c, train, te, y)
                    == y[te]
                ).mean()
            )

        return {
            "inner": float(score),
            "C": float(c),
            "cfg": cfg,
            "acc": acc
        }

    # Reproduce original same-radius search.
    # Also retain the best standalone local kernel
    # at each radius.

    for radius in RADII:

        _, codes = paths(radius)

        S = F[radius]["stkd"]
        Ks = hik(S, S[train])

        stkd[radius] = Ks

        best_local = None
        best_combined = None

        for loc in ("rot1", "rot2", "rot3"):

            with np.load(
                codes / f"{loc}_{tag}.npz"
            ) as code:

                for enc, pyr in itertools.product(
                    ("hard", "soft"), (0, 1)
                ):

                    H = bow(
                        code, enc, pyr,
                        train, y, F[radius]
                    )

                    KL = hik(H, H[train])

                    score, c = tune(
                        KL, col, pair, y, view
                    )

                    cfg = [loc, enc, pyr]

                    if (
                        best_local is None
                        or score > best_local[0] + 1e-9
                    ):

                        best_local = (
                            score, c, KL, cfg
                        )

                    for w in (0.3, 1.0):

                        K = KL + w * (1 + pyr) * Ks

                        score, c = tune(
                            K, col, pair, y, view
                        )

                        if (
                            best_combined is None
                            or score > best_combined[0] + 1e-9
                        ):

                            best_combined = (
                                score, c, K,
                                cfg + [w]
                            )

        score, c, KL, cfg = best_local

        local[radius] = KL
        local_cfg[radius] = cfg

        score, c, K, cfg = best_combined

        best_same_radius[radius] = record(
            K, c, score, cfg
        )

        print(
            tag, radius,
            "local configuration:",
            local_cfg[radius],
            flush=True
        )

    result = {
        "baseline": best_same_radius["R10"],
        "same_radius": best_same_radius,
        "cross_radius": {},
        "selected": {},
        "local_cfg": local_cfg,
    }

    best = {}

    def offer(category, score, c, K, cfg):

        if (
            category not in best
            or score > best[category][0] + 1e-9
        ):

            best[category] = (
                score, c, K, cfg
            )

    # Standalone multiscale descriptors.

    for norm in (False, True):

        for group in GROUPS:

            if len(group) == 1:
                continue

            for category, kernels in (
                ("U3_STKD_multiscale", stkd),
                ("U4_Local_multiscale", local),
            ):

                K = group_kernel(
                    kernels, group, train, norm
                )

                score, c = tune(
                    K, col, pair, y, view
                )

                offer(
                    category, score, c, K,
                    {
                        "radii": list(group),
                        "normalised": norm
                    }
                )

    # Cross-radius and multiscale fusion.
    # Each component is averaged across its radii.

    for norm in (False, True):

        LK = {
            g: group_kernel(local, g, train, norm)
            for g in GROUPS
        }

        SK = {
            g: group_kernel(stkd, g, train, norm)
            for g in GROUPS
        }

        for lg, sg in itertools.product(
            GROUPS, GROUPS
        ):

            fixed = len(lg) == 1 and len(sg) == 1

            key = (
                group_name(lg) + "__"
                + group_name(sg)
            )

            for w in WEIGHTS:

                K = LK[lg] + w * SK[sg]

                score, c = tune(
                    K, col, pair, y, view
                )

                cfg = {
                    "local": list(lg),
                    "stkd": list(sg),
                    "weight": w,
                    "normalised": norm
                }

                if fixed:

                    offer(
                        "U2_cross_radius",
                        score, c, K, cfg
                    )

                    offer(
                        "fixed_" + key,
                        score, c, K, cfg
                    )

                elif len(lg) == 1:

                    offer(
                        "U3_STKD_multiscale_fusion",
                        score, c, K, cfg
                    )

                elif len(sg) == 1:

                    offer(
                        "U4_Local_multiscale_fusion",
                        score, c, K, cfg
                    )

                else:

                    offer(
                        "U5_joint_multiscale",
                        score, c, K, cfg
                    )

                if norm:

                    offer(
                        "U6_normalised_fusion",
                        score, c, K, cfg
                    )

                else:

                    offer(
                        "U6_raw_fusion",
                        score, c, K, cfg
                    )

                offer(
                    "overall_selected",
                    score, c, K, cfg
                )

        print(
            tag,
            "normalised:", norm,
            f"elapsed: {time.time()-start:.1f}s",
            flush=True
        )

    for name, (score, c, K, cfg) in best.items():

        r = record(K, c, score, cfg)

        if name.startswith("fixed_"):

            result["cross_radius"][
                name[6:]
            ] = r

        else:

            result["selected"][name] = r

    return result


def summary():

    pairs = list(
        itertools.combinations(VIEWS, 2)
    )

    results = []

    for p, q in pairs:

        path = OUT / f"pair{p}{q}.json"

        if not path.exists():

            print("Missing:", path)
            return

        results.append(
            json.loads(path.read_text())
        )

    def mean(records):

        return 100 * np.mean([
            a
            for r in records
            for a in r["acc"].values()
        ])

    baseline = mean([
        r["baseline"] for r in results
    ])

    print("\nREPRODUCED BASELINE")
    print(f"R10 combined: {baseline:.2f}%")
    print("Expected: 72.67%")

    print("\nCROSS-RADIUS FUSION")
    print("Rows: Local HOPC; Columns: STK-D")

    print(
        f"{'':<8}" +
        "".join(f"{r:>10}" for r in RADII)
    )

    rows = []

    for lr in RADII:

        values = []

        for sr in RADII:

            key = lr + "__" + sr

            acc = mean([
                r["cross_radius"][key]
                for r in results
            ])

            values.append(acc)

            rows.append({
                "local_radius": lr,
                "stkd_radius": sr,
                "accuracy": acc
            })

        print(
            f"{lr:<8}" +
            "".join(
                f"{a:>9.2f}%"
                for a in values
            )
        )

    with (OUT / "cross_radius.csv").open("w") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nTRAINING-VIEW-SELECTED RESULTS")

    selected_rows = []

    for method in results[0]["selected"]:

        acc = mean([
            r["selected"][method]
            for r in results
        ])

        print(
            f"{method:<35}"
            f"{acc:>8.2f}%"
        )

        selected_rows.append({
            "method": method,
            "accuracy": acc
        })

    with (OUT / "summary.csv").open("w") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(selected_rows[0])
        )

        writer.writeheader()
        writer.writerows(selected_rows)

    print("\nOVERALL SELECTED CONFIGURATIONS")

    for pair, r in zip(pairs, results):

        print(
            pair,
            r["selected"]["overall_selected"]
        )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--data", default="UWA3D-Depth"
    )

    ap.add_argument(
        "--pair",
        choices=("12", "13", "14", "23", "24", "34")
    )

    ap.add_argument(
        "--summary-only",
        action="store_true"
    )

    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)

    if args.summary_only:

        summary()
        return

    seqs = hopc.list_sequences(
        "uwa", args.data
    )

    assert len(seqs) == 1070

    y = np.array([s[2] for s in seqs])
    view = np.array([s[4] for s in seqs])

    F = {
        r: load_features(r, seqs)
        for r in RADII
    }

    for pair in itertools.combinations(VIEWS, 2):

        tag = f"{pair[0]}{pair[1]}"

        if args.pair and tag != args.pair:
            continue

        dst = OUT / f"pair{tag}.json"

        if dst.exists():

            print("Skipping completed pair:", tag)
            continue

        start = time.time()

        result = evaluate_pair(
            pair, seqs, F, y, view
        )

        tmp = dst.with_suffix(".tmp")

        tmp.write_text(
            json.dumps(result, indent=2)
        )

        os.replace(tmp, dst)

        print(
            "Completed pair", tag,
            f"{time.time()-start:.1f}s",
            flush=True
        )

    summary()


if __name__ == "__main__":
    main()
