"""
Summarise the experiment grid: mean +/- std over seeds, and the two differences the
bn_only control exists to separate.

    python scripts/summarize.py
    python scripts/summarize.py --runs runs --split target_test --metric macro_f1
    python scripts/summarize.py --csv results.csv        # also write a table for the report

Reads runs/<method>/<run>/metrics.json, which src/train.py writes at the end of every run.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["baseline", "bn_only", "coral", "dann", "oracle"]


def _backbone_from_config(run_dir):
    """Older runs predate metrics.json recording the backbone; read it from the saved config."""
    cfg = run_dir / "config.yaml"
    if cfg.exists():
        for line in cfg.read_text().splitlines():
            if line.strip().startswith("backbone:"):
                return line.split(":", 1)[1].strip()
    return "?"


def load(runs_dir):
    rows = []
    for f in sorted(glob.glob(str(Path(runs_dir) / "*" / "*" / "metrics.json"))):
        try:
            d = json.load(open(f))
        except Exception as e:
            print(f"  skipping {f}: {e}")
            continue
        row = {"method": d["method"], "seed": d["seed"], "run_dir": d.get("run_dir", f),
               "backbone": d.get("backbone") or _backbone_from_config(Path(f).parent),
               # the run folder is the configuration's identity: two runs can share
               # (backbone, method) and still be different experiments. Older runs
               # predate the "group" key, and falling back to d["method"] collapsed
               # baseline / baseline_dinov2_ft2 / baseline_frozen_r34 into one row.
               "group": d.get("group") or Path(f).parent.parent.name,
               "epochs_run": d.get("epochs_run"), "best_epoch_score": d.get("best_epoch_score"),
               "minutes": (d.get("train_seconds") or 0) / 60}
        for split, m in d["splits"].items():
            for k, v in m.items():
                row[f"{split}/{k}"] = v
        rows.append(row)
    if not rows:
        raise SystemExit(f"no metrics.json found under {runs_dir}/*/*/")
    df = pd.DataFrame(rows)
    df["method"] = pd.Categorical(df["method"],
                                  [m for m in ORDER if m in set(df["method"])] +
                                  sorted(set(df["method"]) - set(ORDER)), ordered=True)
    return df.sort_values(["method", "seed"]).reset_index(drop=True)


def table(df, splits, metric, by=("method",)):
    """mean +/- std over seeds, one row per method (per backbone when several are present)."""
    out = []
    for key, g in df.groupby(list(by), observed=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["seeds"] = len(g)
        for s in splits:
            col = f"{s}/{metric}"
            if col in g:
                row[s] = g[col].mean()
                # ddof=1 is the sample std, the right one for 'how much does a rerun vary'
                row[f"{s}_sd"] = g[col].std(ddof=1) if len(g) > 1 else np.nan
        out.append(row)
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description="Summarise the experiment grid.")
    p.add_argument("--runs", default="runs")
    p.add_argument("--splits", nargs="*", default=["source_val", "target_test", "test"])
    p.add_argument("--metric", default="macro_f1")
    p.add_argument("--csv", default=None, help="also write the per-run table here")
    args = p.parse_args()

    df = load(args.runs)
    metric = args.metric
    # One row per run GROUP. Grouping by (backbone, method) is not enough: a frozen and a
    # fine-tuned DINOv2 baseline share both and are different experiments.
    by = ("group", "backbone", "method")
    configs = sorted(set(df["group"]))
    if len(configs) > 1:
        print(f"NOTE: {len(configs)} run groups present. Each is a separate configuration and "
              f"they are never averaged together. Compare across them only deliberately - a "
              f"backbone or freezing change means the whole grid has to be re-run.\n")

    # ---------------------------------------------------------------- every run
    print(f"all runs ({len(df)})\n")
    print(f"{'group':<24}{'backbone':<16}{'seed':>5}{'ep':>4}{'min':>7}" +
          "".join(f"{s:>14}" for s in args.splits))
    for _, r in df.sort_values(["group", "seed"]).iterrows():
        print(f"{str(r['group']):<24}{str(r['backbone']):<16}{r['seed']:>5}"
              f"{r['epochs_run'] or 0:>4}{r['minutes']:>7.0f}" +
              "".join(f"{r.get(f'{s}/{metric}', float('nan')):>14.4f}" for s in args.splits))

    # ---------------------------------------------------------------- mean +/- sd
    t = table(df, args.splits, metric, by=by)
    print(f"\n\nmean +/- sd over seeds  ({metric})\n")
    print(f"{'group':<24}{'backbone':<16}{'n':>3}" + "".join(f"{s:>20}" for s in args.splits))
    missing = [s for s in args.splits if s not in t.columns]
    if missing:
        # a metric name that no run recorded (e.g. "f1" instead of "f1/minor-damage")
        # used to surface as KeyError deep in the print loop
        have = sorted({c.split("/", 1)[1] for c in df.columns
                       if "/" in c and c.split("/", 1)[0] in set(args.splits)})
        print(f"\n  no '{metric}' recorded for split(s): {', '.join(missing)}")
        print(f"  metrics available: {', '.join(have)}\n")
    for _, r in t.iterrows():
        cells = ""
        for s in args.splits:
            if s not in r or pd.isna(r.get(s, np.nan)):
                cells += f"{'-':>20}"
                continue
            sd = r.get(f"{s}_sd", np.nan)
            cells += f"{r[s]:>13.4f} +/-{sd:>5.4f}" if pd.notna(sd) else f"{r[s]:>20.4f}"
        print(f"{str(r['group']):<24}{str(r['backbone']):<16}{int(r['seeds']):>3}" + cells)

    # ---------------------------------------------------------------- the decomposition
    # the decomposition only makes sense inside one backbone, and needs both control runs
    grid = t[t["group"] == t["method"]]        # the baseline/bn_only/coral/dann grid
    groups = [(b, grid[grid["backbone"] == b]) for b in sorted(set(grid["backbone"]))]
    groups = [(b, g) for b, g in groups if {"baseline", "bn_only"} <= set(g["method"].astype(str))]
    if not groups:
        print("\n(the baseline -> bn_only -> coral/dann decomposition needs both a baseline "
              "and a bn_only run with the same backbone)")
    for bname, t in groups:
        head = f"  [{bname}]" if bname else ""
        print(f"\n\nwhat each part contributes{head}  ({metric}, mean over seeds)\n")
        have = set(t["method"].astype(str))
        base_sd = t.loc[t["method"].astype(str) == "baseline"]
        for s in args.splits:
            get = lambda m: float(t.loc[t["method"].astype(str) == m, s].iloc[0])
            noise = float(base_sd[f"{s}_sd"].iloc[0]) if pd.notna(base_sd[f"{s}_sd"].iloc[0]) else np.nan
            print(f"  [{s}]   baseline seed-to-seed sd = {noise:.4f}"
                  f"{'   <- a gain smaller than this is not a result' if pd.notna(noise) else ''}")
            bn = get("bn_only") - get("baseline")
            print(f"    BatchNorm adaptation   baseline -> bn_only   {bn:+.4f}  {verdict(bn, noise)}")
            for m in ("coral", "dann"):
                if m in have:
                    d = get(m) - get("bn_only")
                    print(f"    {m + ' alignment loss':<22} bn_only  -> {m:<7} {d:+.4f}  {verdict(d, noise)}")
            print()

    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"per-run table written to {args.csv}")


def verdict(delta, noise):
    if not np.isfinite(noise):
        return ""
    if abs(delta) < noise:
        return "within noise"
    return "above noise" if delta > 0 else "WORSE, beyond noise"


if __name__ == "__main__":
    main()
