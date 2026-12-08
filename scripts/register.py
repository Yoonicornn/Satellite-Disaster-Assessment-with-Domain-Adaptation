"""Experiment register: every run group, what it tests, and its headline numbers.

    python scripts/register.py                      # the register
    python scripts/register.py --md register.md     # markdown for the report
    python scripts/register.py --missing            # only what is still single-seed

Groups are classified from the run-group name, so the register stays correct as runs
are added. Nothing here is hand-maintained except FAMILY_PURPOSE below.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize import load                                   # noqa: E402

METHODS = ["baseline", "bn_only", "coral", "dann", "cdan", "oracle", "finetune", "src"]

# what each experiment family is for. Keyed by the family id built in classify().
FAMILY_PURPOSE = {
    "main":        "Main grid: does alignment beat source-only on an unseen region?",
    "aug":         "Does photometric augmentation change the ranking, or just the level?",
    "strength":    "Is the failure under-powered alignment? (lambda x5 / x200)",
    "disc":        "Is the failure an under-powered discriminator? (wider, deeper)",
    "paper2":      "Reproduce Mouradi & Kshirsagar: unsharp + supervised fine-tune.",
    "reversed":    "Does the result hold with the domains swapped (source = us-south)?",
}

ORDER = ["main", "aug", "strength", "disc", "paper2", "reversed"]


def classify(group, backbone):
    """(family, method, backbone, variant) from a run-group name."""
    g = group
    method = next((m for m in METHODS if g == m or g.startswith(m + "_")), "?")
    aug = "_aug" in g
    rev = "_rev" in g or g.endswith("rev")

    if "disc" in g:
        fam = "disc"
    elif re.search(r"(lam\d+|lmax\d+)", g):
        fam = "strength"
    elif "unsharp" in g or method in ("finetune", "src"):
        fam = "paper2"
    elif rev:
        fam = "reversed"
    elif aug:
        fam = "aug"
    else:
        fam = "main"

    var = []
    m = re.search(r"lam(\d+)", g)
    if m:
        var.append(f"lambda x{m.group(1)}")
    m = re.search(r"lmax(\d+)", g)
    if m:
        var.append(f"lambda_max {m.group(1)}")
    if "discC" in g:
        var.append("disc C (widest)")
    if "unsharp" in g:
        var.append("unsharp")
    if "ft2" in g:
        var.append("last 2 blocks trainable")
    if rev:
        var.append("domains swapped")
    return fam, method, backbone, ", ".join(var) or "-"


def build(runs_dir, split_cols):
    df = load(runs_dir)
    rows = []
    for g, sub in df.groupby("group", observed=True):
        bb = sub["backbone"].iloc[0]
        fam, method, _, var = classify(str(g), bb)
        r = {"family": fam, "group": str(g), "method": method,
             "backbone": "ResNet-34" if "resnet" in bb else "DINOv2",
             "aug": "yes" if "_aug" in str(g) else "no",
             "variant": var, "seeds": len(sub),
             "seed_list": ",".join(str(s) for s in sorted(sub["seed"].unique()))}
        for s in split_cols:
            col = f"{s}/macro_f1"
            if col in sub:
                r[s] = sub[col].mean()
                r[f"{s}_sd"] = sub[col].std(ddof=1) if len(sub) > 1 else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    out["_f"] = out["family"].map({f: i for i, f in enumerate(ORDER)}).fillna(99)
    return out.sort_values(["_f", "backbone", "aug", "group"]).drop(columns="_f")


def cell(r, s):
    if s not in r or pd.isna(r.get(s, np.nan)):
        return f"{'-':>16}"
    sd = r.get(f"{s}_sd", np.nan)
    return f"{r[s]:>9.4f}+/-{sd:<6.4f}" if pd.notna(sd) else f"{r[s]:>10.4f}      "


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--splits", nargs="*",
                   default=["source_val", "target_test", "test"])
    p.add_argument("--md", default=None, help="write a markdown table here")
    p.add_argument("--missing", action="store_true",
                   help="only list groups with fewer than 3 seeds")
    args = p.parse_args()

    t = build(args.runs, args.splits)
    if args.missing:
        t = t[t["seeds"] < 3]
        if t.empty:
            print("\nevery run group has 3 or more seeds.\n")
            return
        print(f"\n{len(t)} group(s) still single- or double-seeded "
              f"(their gaps cannot be separated from seed noise):\n")

    head = (f"{'group':<30}{'method':<10}{'backbone':<11}{'aug':<5}{'n':>2}  "
            + "".join(f"{s:>16}" for s in args.splits))
    for fam in [f for f in ORDER if f in set(t["family"])] + \
               sorted(set(t["family"]) - set(ORDER)):
        sub = t[t["family"] == fam]
        print(f"\n{'=' * len(head)}")
        print(f"{fam.upper()}   {FAMILY_PURPOSE.get(fam, '')}")
        print("=" * len(head))
        print(head)
        for _, r in sub.iterrows():
            print(f"{r['group']:<30}{r['method']:<10}{r['backbone']:<11}"
                  f"{r['aug']:<5}{int(r['seeds']):>2}  "
                  + "".join(cell(r, s) for s in args.splits))
            if r["variant"] != "-":
                print(f"{'':<30}  -> {r['variant']}")

    n1 = int((t["seeds"] < 3).sum())
    print(f"\n\n{len(t)} run groups, {int(t['seeds'].sum())} runs. "
          f"{n1} group(s) with fewer than 3 seeds.")
    print("test = caribbean (held-out event), target_test = us-south, "
          "source_val = us-central.")

    if args.md:
        cols = (["family", "group", "method", "backbone", "aug", "variant", "seeds"]
                + [c for c in args.splits if c in t.columns])
        Path(args.md).write_text(t[cols].to_markdown(index=False, floatfmt=".4f"))
        print(f"\nwrote {args.md}")


if __name__ == "__main__":
    main()
