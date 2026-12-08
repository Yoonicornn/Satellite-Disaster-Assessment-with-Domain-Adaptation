"""Per-class F1 for one split, mean +/- sd over seeds, one row per run group.

    python scripts/per_class.py                                   # caribbean (test)
    python scripts/per_class.py --split target_test
    python scripts/per_class.py --groups baseline baseline_aug finetune_unsharp

Prints the four class columns side by side, which summarize.py cannot do: it takes
one --metric at a time, so the per-class table would need four invocations.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import load                                   # noqa: E402

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--split", default="test", help="test = caribbean")
    p.add_argument("--seed", type=int, default=None,
                   help="report this seed only, instead of the mean over seeds")
    p.add_argument("--groups", nargs="*", default=None,
                   help="run groups to include, in order (default: all)")
    p.add_argument("--csv", default=None)
    args = p.parse_args()

    df = load(args.runs)
    cols = [f"{args.split}/f1/{c}" for c in CLASSES]
    have = [c for c in cols if c in df.columns]
    if not have:
        raise SystemExit(f"no per-class f1 recorded for split '{args.split}'. "
                         f"Splits present: "
                         f"{sorted({c.split('/')[0] for c in df.columns if '/' in c})}")

    if args.seed is not None:
        df = df[df["seed"] == args.seed]
        if df.empty:
            raise SystemExit(f"no runs with seed {args.seed}")
    keep = df if args.groups is None else df[df["group"].isin(args.groups)]
    if keep.empty:
        raise SystemExit(f"none of {args.groups} found. Groups present: "
                         f"{sorted(df['group'].unique())}")

    rows = []
    for g, sub in keep.groupby("group", observed=True):
        r = {"group": g, "backbone": sub["backbone"].iloc[0], "n": len(sub)}
        for c in CLASSES:
            col = f"{args.split}/f1/{c}"
            if col in sub:
                r[c] = sub[col].mean()
                r[f"{c}_sd"] = sub[col].std(ddof=1) if len(sub) > 1 else np.nan
        r["macro_f1"] = sub.get(f"{args.split}/macro_f1", pd.Series(dtype=float)).mean()
        rows.append(r)

    out = pd.DataFrame(rows)
    if args.groups:                      # keep the order the user asked for
        out["_o"] = out["group"].map({g: i for i, g in enumerate(args.groups)})
        out = out.sort_values("_o").drop(columns="_o")
    else:
        out = out.sort_values("macro_f1", ascending=False)

    tag = f"seed {args.seed} only" if args.seed is not None else "mean +/- sd over seeds"
    print(f"\nper-class F1 on '{args.split}'   ({tag})\n")
    print(f"{'group':<26}{'backbone':<16}{'n':>2}  "
          + "".join(f"{c:>20}" for c in CLASSES) + f"{'macro':>10}")
    for _, r in out.iterrows():
        cells = ""
        for c in CLASSES:
            if c not in r or pd.isna(r[c]):
                cells += f"{'-':>20}"
                continue
            sd = r.get(f"{c}_sd", np.nan)
            cells += (f"{r[c]:>13.3f} +/-{sd:>5.3f}" if pd.notna(sd)
                      else f"{r[c]:>20.3f}")
        print(f"{str(r['group']):<26}{str(r['backbone']):<16}{int(r['n']):>2}  "
              f"{cells}{r['macro_f1']:>10.3f}")

    if args.csv:
        out.to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
