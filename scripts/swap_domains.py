"""
Build a reversed-direction crops folder: source = us-south, target = us-central.

Nothing is re-cut. The crops are stored one array per split, so reversing the two domains
is a rename of those arrays plus a remap of the manifest's `split` column. Pixel data,
row indices, labels and the group-disjoint stratified splitting all carry over untouched.

    old split        location     ->  new split
    target_train     us-south         source_train     (now labelled, trains the model)
    target_test      us-south         source_val       (now picks the best epoch)
    source_train     us-central       target_train     (now unlabelled target batches)
    source_val       us-central       target_test      (now the main held-out result)
    test             caribbean        test             (unchanged)

Why this is worth running: us-south is tuscaloosa-tornado AND hurricane-michael, so the
source domain now contains hurricane damage for the first time. Section 10.2 found the
hazard axis costs -0.267 and nothing we tried moved it. This tests it directly - if the
caribbean score jumps, the hazard gap was a training-coverage problem, not a method problem.

    python scripts/swap_domains.py                      # copies the arrays (safe, portable)
    python scripts/swap_domains.py --link               # symlinks instead (instant, local only)
    python scripts/swap_domains.py --out crops/rev_64

Then train against it with  data.crops_dir=crops/wind_64_rev.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd

# old split -> new split
SWAP = {
    "target_train": "source_train",
    "target_test": "source_val",
    "source_train": "target_train",
    "source_val": "target_test",
    "test": "test",
}


def main():
    p = argparse.ArgumentParser(description="Reverse source and target domains.")
    p.add_argument("--crops", default="crops/wind_64")
    p.add_argument("--out", default=None, help="default: <crops>_rev")
    p.add_argument("--link", action="store_true", help="symlink the arrays instead of copying")
    p.add_argument("--force", action="store_true", help="overwrite an existing output folder")
    args = p.parse_args()

    src = Path(args.crops)
    out = Path(args.out) if args.out else src.parent / (src.name + "_rev")
    if not (src / "manifest.csv").exists():
        raise SystemExit(f"{src}/manifest.csv not found")
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} already exists - pass --force to overwrite")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    man = pd.read_csv(src / "manifest.csv")
    unknown = set(man["split"]) - set(SWAP)
    if unknown:
        raise SystemExit(f"manifest has splits this script does not know: {sorted(unknown)}")

    # ---- arrays: one rename per split, content untouched
    for old, new in SWAP.items():
        for kind in ("pre", "post"):
            s = src / f"{old}_{kind}.npy"
            d = out / f"{new}_{kind}.npy"
            if not s.exists():
                raise SystemExit(f"missing {s}")
            if args.link:
                os.symlink(s.resolve(), d)
            else:
                shutil.copy2(s, d)

    # ---- manifest: remap the split column, everything else carries over
    man["orig_split"] = man["split"]
    man["split"] = man["split"].map(SWAP)
    man.to_csv(out / "manifest.csv", index=False)

    info = {}
    if (src / "extract_info.json").exists():
        info = json.loads((src / "extract_info.json").read_text())
    info["reversed_from"] = str(src)
    info["swap"] = SWAP
    (out / "extract_info.json").write_text(json.dumps(info, indent=2))

    # ---- report
    print(f"wrote {out}  ({'symlinked' if args.link else 'copied'} arrays)\n")
    g = man.groupby(["split", "location"]).size().reset_index(name="n")
    order = ["source_train", "source_val", "target_train", "target_test", "test"]
    print(f"{'new split':<15}{'location':<13}{'n':>9}   events")
    for s in order:
        sub = man[man["split"] == s]
        if sub.empty:
            continue
        locs = ", ".join(sorted(sub["location"].unique()))
        evs = ", ".join(sorted(sub["event"].unique()))
        print(f"{s:<15}{locs:<13}{len(sub):>9,}   {evs}")

    print("\nclass share per new role (no-damage, minor, major, destroyed)")
    for s in order:
        sub = man[man["split"] == s]
        if sub.empty:
            continue
        v = sub["label_id"].value_counts(normalize=True).reindex(range(4), fill_value=0)
        print(f"  {s:<15}{[round(x, 3) for x in v.tolist()]}")

    # the sanity check that matters: rows must still index their own array correctly
    import numpy as np
    bad = []
    for s in order:
        sub = man[man["split"] == s]
        if sub.empty:
            continue
        n = np.load(out / f"{s}_pre.npy", mmap_mode="r").shape[0]
        if int(sub["row"].max()) >= n or len(sub) != n:
            bad.append((s, len(sub), n, int(sub["row"].max())))
    if bad:
        print("\nROW/ARRAY MISMATCH:")
        for s, m, n, mx in bad:
            print(f"  {s}: manifest {m} rows, array {n}, max row index {mx}")
        raise SystemExit(1)
    print("\nrow indices check out against every array.")
    print(f"\ntrain with:  --set data.crops_dir={out}")


if __name__ == "__main__":
    main()
