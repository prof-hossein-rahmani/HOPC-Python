import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import hopc
import extract_uwa_v2 as base


RADII = {
    "R05": 0.05,
    "R10": 0.10,
    "R15": 0.15,
    "R20": 0.20,
}

METHODS = (
    "Holistic HOPC",
    "STK-D",
    "Local HOPC",
    "Local HOPC+STK-D",
)

ROOT = Path("uwa_radius_experiments")


def extract_all(args):

    seqs = hopc.list_sequences("uwa", args.data)

    assert len(seqs) == 1070, len(seqs)

    baseline = Path(args.baseline)

    with (baseline / "heights.json").open() as f:
        heights = json.load(f)

    start = time.time()
    done = 0

    for name, path, *_ in seqs:

        pending = []

        for cfg in args.configs:

            folder = ROOT / cfg / "features"
            folder.mkdir(parents=True, exist_ok=True)

            dst = folder / (name + ".npz")

            if not dst.exists():
                pending.append((cfg, dst))

        if not pending:
            continue

        if done >= args.limit:
            break

        depth = hopc.load_uwa(path)
        height = heights[name]

        assert np.isfinite(height) and height > 0

        for cfg, dst in pending:

            t0 = time.time()

            result = base.extract(
                depth,
                height,
                sigma=RADII[cfg]
            )

            required = (
                "hol_653p",
                "hol_653",
                "loc_rot1",
                "loc_rot2",
                "loc_rot3",
                "stkd",
                "t",
            )

            for key in required:

                assert key in result
                assert np.isfinite(result[key]).all()

            assert result["hol_653p"].shape == (5400,)
            assert result["hol_653"].shape == (5400,)
            assert result["stkd"].shape == (600,)

            n = len(result["t"])

            for m in (1, 2, 3):
                assert result[f"loc_rot{m}"].shape == (n, 720)

            if cfg == "R10":

                with np.load(
                    baseline / (name + ".npz")
                ) as old:

                    for key in required:

                        assert old[key].shape == result[key].shape

                        if not np.allclose(
                            old[key],
                            result[key],
                            rtol=1e-5,
                            atol=1e-6
                        ):
                            raise ValueError(
                                f"Baseline mismatch: {name} {key}"
                            )

                print(
                    name,
                    "R10 baseline verified",
                    flush=True
                )

            tmp = dst.with_suffix(".tmp.npz")

            np.savez(tmp, **result)
            os.replace(tmp, dst)

            print(
                name,
                cfg,
                "STKs:", n,
                f"time: {time.time()-t0:.2f}s",
                flush=True
            )

        done += 1

        print(
            f"Completed {done} new sequences | "
            f"{time.time()-start:.1f}s",
            flush=True
        )

    print("\nEXTRACTION STATUS")

    for cfg in args.configs:

        folder = ROOT / cfg / "features"

        completed = sum(
            (folder / (s[0]+".npz")).exists()
            for s in seqs
        )

        print(cfg, completed, "/", len(seqs))


def feature_folder(cfg, args):

    if cfg == "R10":
        return Path(args.baseline)

    return ROOT / cfg / "features"


def check_features(cfg, args):

    seqs = hopc.list_sequences("uwa", args.data)

    folder = feature_folder(cfg, args)

    missing = [
        s[0] for s in seqs
        if not (folder / (s[0]+".npz")).exists()
    ]

    if missing:
        raise RuntimeError(
            f"{cfg}: {len(missing)} missing feature files"
        )

    return folder


def run_codebooks(args):

    for cfg in args.configs:

        if cfg == "R10":
            print("R10: reuse existing codebooks")
            continue

        feat = check_features(cfg, args)

        out = ROOT / cfg / "codes"
        out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            "-u",
            "codebook_uwa.py",
            args.data,
            str(feat),
            str(out),
        ]

        print("\nRunning codebooks:", cfg, flush=True)

        subprocess.check_call(cmd)


def run_evaluation(args):

    for cfg in args.configs:

        if cfg == "R10":
            print("R10: reuse existing results")
            continue

        feat = check_features(cfg, args)

        codes = ROOT / cfg / "codes"
        out = ROOT / cfg / "results"

        out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            "-u",
            "evaluate_uwa.py",
            args.data,
            str(feat),
            str(codes),
            str(out),
        ]

        print("\nEvaluating:", cfg, flush=True)

        subprocess.check_call(cmd)


def result_folder(cfg, args):

    if cfg == "R10":
        return Path(args.baseline_results)

    return ROOT / cfg / "results"


def summarize(args):

    import itertools

    pairs = list(
        itertools.combinations((1, 2, 3, 4), 2)
    )

    all_results = {}

    for cfg in RADII:

        folder = result_folder(cfg, args)

        files = [
            folder / f"pair{p}{q}.json"
            for p, q in pairs
        ]

        if not all(f.exists() for f in files):
            print(cfg, "results incomplete")
            continue

        all_results[cfg] = {
            f"{p}{q}": json.loads(f.read_text())
            for (p, q), f in zip(pairs, files)
        }

    rows = []

    print("\nFIXED-RADIUS RESULTS\n")

    print(
        f"{'Config':<8}"
        f"{'Holistic':>12}"
        f"{'STK-D':>12}"
        f"{'Local':>12}"
        f"{'Combined':>12}"
    )

    for cfg, R in all_results.items():

        row = {"configuration": cfg}

        for method in METHODS:

            acc = [
                100 * R[f"{p}{q}"][method]["acc"][str(v)]
                for p, q in pairs
                for v in (1, 2, 3, 4)
                if v not in (p, q)
            ]

            row[method] = float(np.mean(acc))

        rows.append(row)

        print(
            f"{cfg:<8}" +
            "".join(
                f"{row[m]:>11.2f}%"
                for m in METHODS
            )
        )

    if rows:

        ROOT.mkdir(exist_ok=True)

        with (ROOT / "summary.csv").open("w") as f:

            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )

            writer.writeheader()
            writer.writerows(rows)

    if len(all_results) != len(RADII):

        print("\nRadius selection requires all configurations.")
        return

    print("\nTRAINING-VIEW-BASED RADIUS SELECTION\n")

    selected_rows = []

    for method in METHODS:

        acc = []
        choices = {}

        for p, q in pairs:

            tag = f"{p}{q}"

            # Radius selected by existing inner
            # training-view validation score.
            best = max(
                RADII,
                key=lambda cfg:
                    all_results[cfg][tag][method]["inner"]
            )

            choices[tag] = best

            r = all_results[best][tag][method]

            for v in (1, 2, 3, 4):

                if v not in (p, q):

                    score = 100 * r["acc"][str(v)]
                    acc.append(score)

                    selected_rows.append({
                        "method": method,
                        "training_views": tag,
                        "test_view": v,
                        "selected_radius": best,
                        "inner_accuracy": 100*r["inner"],
                        "test_accuracy": score,
                    })

        print(
            method,
            f"{np.mean(acc):.2f}%",
            choices
        )

    with (ROOT / "selected_results.csv").open("w") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(selected_rows[0])
        )

        writer.writeheader()
        writer.writerows(selected_rows)


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "mode",
        choices=[
            "extract",
            "codebook",
            "evaluate",
            "summary"
        ]
    )

    ap.add_argument(
        "--data",
        default="UWA3D-Depth"
    )

    ap.add_argument(
        "--baseline",
        default="feat_u"
    )

    ap.add_argument(
        "--baseline-results",
        default="results_u"
    )

    ap.add_argument(
        "--configs",
        nargs="+",
        choices=list(RADII),
        default=["R05", "R15", "R20"]
    )

    ap.add_argument(
        "--limit",
        type=int,
        default=1070
    )

    args = ap.parse_args()

    if args.mode == "extract":
        extract_all(args)

    elif args.mode == "codebook":
        run_codebooks(args)

    elif args.mode == "evaluate":
        run_evaluation(args)

    else:
        summarize(args)


if __name__ == "__main__":
    main()
