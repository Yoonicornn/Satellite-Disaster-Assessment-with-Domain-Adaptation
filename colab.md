# Running the reversed-domain experiment on Colab

Everything needed to set up, launch, monitor and resume the Colab runs for the ECSE552
satellite damage project. Written so a fresh session can be brought up from scratch.

Repo: <https://github.com/Yoonicornn/Satellite-Disaster-Assessment-with-Domain-Adaptation>
Drive folder: `/content/drive/MyDrive/McGill/ECSE552/Final_project/`

---

## 1. What this experiment is

Normally: **source = us-central** (joplin + moore, tornado only), target = us-south,
held-out test = caribbean.

Reversed (`crops/wind_64_rev`): **source = us-south** (tuscaloosa-tornado **+
hurricane-michael**), target = us-central, test = caribbean unchanged.

The point: us-south contains hurricane damage, so the source domain covers the hazard type
for the first time. Section 10.2 of `analysis.md` found the hazard axis costs −0.267 macro-F1
and nothing we tried moved it. This tests whether that gap was a **training-coverage** problem
rather than a method problem.

**Only the `test` (caribbean) column is comparable across directions.** It is the same 22,617
buildings either way. `source_val` and `target_test` are different events now, so their numbers
cannot be compared to the original-direction table.

### Result so far

| run | source_val | target_test | **test (caribbean)** |
|---|---|---|---|
| `baseline` (original direction, seed 3) | 0.7147 | 0.5316 | 0.2143 |
| `baseline_rev` (seed 3) | 0.5017 | 0.6449 | **0.2808** |

**+0.0665 on caribbean**, about 15x the baseline's 3-seed spread of ±0.0045. Real.

Note `target_test` (0.6449) is *higher* than `source_val` (0.5017). That is not generalisation
— the reversed target is tornado-only (easy) while the reversed validation set contains
hurricane-michael (hard). There is effectively a negative domain gap in this direction, so
`target_test` is not an adaptation result here.

### Three confounds, not yet separated

The reversed source differs in three ways at once:

1. **Hazard coverage** — hurricane in the source. The hypothesis.
2. **32% more data** — 41,272 vs 31,339 training buildings.
3. **Less label shift** — TVD to caribbean drops 0.567 → 0.495 (us-south is 21% minor-damage,
   us-central 8.3%, caribbean 54.5%).

Any of these could explain +0.067. A size control (subsample us-south to 31,339) would rule
out #2. Say this plainly in the report rather than claiming hazard coverage alone.

---

## 2. One-time setup (local machine)

```bash
python scripts/swap_domains.py            # real copies, NOT --link
zip -r -0 wind_64_rev.zip crops/wind_64_rev
```

`-0` because uint8 crops do not compress. Expect ~2.7 GB. Upload `wind_64_rev.zip` to the
Drive folder through the browser. Do this once, not per session.

Check `scripts/swap_domains.py` output says `source_train` is **us-south /
hurricane-michael + tuscaloosa-tornado** before trusting it.

---

## 3. Per-session setup (run these cells every time)

Runtime -> Change runtime type -> **T4 GPU**. An A100 is not worth it: the workload is
ResNet-34 on 64x64 crops and is data-loader bound, not GPU bound.

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
!nvidia-smi --query-gpu=name,memory.total --format=csv

!cp "/content/drive/MyDrive/McGill/ECSE552/Final_project/wind_64_rev.zip" /content/
!cd /content && unzip -q wind_64_rev.zip

!git clone https://github.com/Yoonicornn/Satellite-Disaster-Assessment-with-Domain-Adaptation.git /content/proj
!mkdir -p /content/proj/crops && mv /content/crops/wind_64_rev /content/proj/crops/

!pip install -q timm pydantic pyyaml albumentations==2.0.8 simsimd stringzilla
```

**Crops must live on local disk, never on Drive.** The Dataset memory-maps the `.npy` files and
memmap over Drive's FUSE mount is crippling.

### Point `runs/` and `logs/` at Drive

```bash
!mkdir -p "/content/drive/MyDrive/McGill/ECSE552/Final_project/runs"
!mkdir -p "/content/drive/MyDrive/McGill/ECSE552/Final_project/logs"
!rm -rf /content/proj/runs /content/proj/logs
!ln -sfn "/content/drive/MyDrive/McGill/ECSE552/Final_project/runs" /content/proj/runs
!ln -sfn "/content/drive/MyDrive/McGill/ECSE552/Final_project/logs" /content/proj/logs
!ls -ld /content/proj/runs /content/proj/logs
```

Both lines must start with `lrwxrwxrwx` and show `->`. The `rm -rf` first is required —
`ln -sfn` into an **existing real directory** silently creates the link *inside* it.

Symlinks rather than `run.out_dir`, because `run.sh` and `summarize.py` glob a literal `runs/`.
Measured cost of writing checkpoints to Drive: **0.7 s/epoch** out of ~74 s. Negligible, and it
is what makes a disconnect survivable.

### Verify

```bash
%cd /content/proj
!ls crops/wind_64_rev/ && python -c "import torch;print(torch.cuda.is_available())"
```

---

## 4. Launching the queue

### Cell A — write the script (`%%writefile` must be the first line)

```python
%%writefile /content/proj/queue.sh
set -u
cd /content/proj
for m in bn_only coral dann cdan; do
  python -m src.train --config configs/$m.yaml --resume --set \
    run.seed=3 optim.epochs=25 optim.early_stop=0 run.group=${m}_rev \
    data.crops_dir=crops/wind_64_rev data.workers=4 log.progress=false \
    > logs/${m}_rev.log 2>&1
  echo "finished ${m}_rev $(date '+%H:%M')"
done
for m in baseline bn_only coral dann cdan; do
  python -m src.train --config configs/$m.yaml --resume --set \
    run.seed=3 optim.epochs=25 optim.early_stop=0 run.group=${m}_dinov2_ft2_rev \
    model.backbone=dinov2_vits14 model.input_size=126 model.trainable_blocks=2 \
    data.crops_dir=crops/wind_64_rev data.workers=4 log.progress=false \
    > logs/${m}_dinov2_ft2_rev.log 2>&1
  echo "finished ${m}_dinov2_ft2_rev $(date '+%H:%M')"
done
echo "ALL DONE $(date)"
```

### Cell B — launch detached

```python
import os, subprocess
log = open("/content/proj/logs/queue.log", "w")
p = subprocess.Popen(
    ["bash", "queue.sh"],
    cwd="/content/proj",
    stdout=log, stderr=subprocess.STDOUT,
    env={**os.environ, "PYTHONUNBUFFERED": "1"},
    start_new_session=True,
)
print("started pid", p.pid)
```

`start_new_session=True` is load-bearing — it puts the queue in its own process group so
interrupting a notebook cell cannot kill it. A `!... &` launch is NOT safe: it lands in the
kernel's process group and dies with a `KeyboardInterrupt` the moment you press stop.

### Timing (measured on T4, reversed data)

| run | minutes |
|---|---|
| resnet baseline | 30 (74 s/epoch) |
| resnet bn_only | ~38 |
| resnet coral / dann | ~55 |
| resnet cdan | ~58 |
| dinov2 ft2 baseline | ~100 |
| dinov2 ft2 + DA | ~175–190 |

ResNet set ~3h 26m. DINOv2 set ~13h, needs two or three sessions.

---

## 5. Monitoring

Leave this running — it also keeps the session alive. Free Colab drops a session after ~90 min
with no kernel activity, and a detached process does **not** count as activity.

```python
import time, glob, os, pandas as pd
from IPython.display import clear_output

COLS = {"epoch": "ep", "loss": "train_loss", "source_val/loss": "val_loss",
        "source_val/macro_f1": "val_f1", "source_val/accuracy": "val_acc",
        "target_test/macro_f1": "tgt_f1", "target_test/accuracy": "tgt_acc"}

while True:
    clear_output(wait=True)
    files = sorted(glob.glob('/content/proj/runs/*_rev*/*/history.csv'))
    done, active = [], None
    for f in files:
        g, dirn = f.split('/')[-3], os.path.dirname(f)
        if os.path.exists(os.path.join(dirn, "metrics.json")):
            done.append(g)
        elif active is None or os.path.getmtime(f) > os.path.getmtime(active[1]):
            active = (g, f)
    if active:
        g, f = active
        d = pd.read_csv(f)
        have = {k: v for k, v in COLS.items() if k in d.columns}
        print(f"=== {g}   epoch {len(d)}/25   eta {(25-len(d))*d.seconds.mean()/60:.0f} min\n")
        print(d[list(have)].rename(columns=have).round(4).tail(12).to_string(index=False))
        b = d["source_val/macro_f1"].idxmax()
        print(f"\nbest: ep {int(d['epoch'][b])}  val_f1 {d['source_val/macro_f1'][b]:.4f}")
    else:
        print("waiting for epoch 1...")
    print("\ndone: " + (", ".join(done) if done else "none yet") + "   " + time.strftime('%H:%M:%S'))
    time.sleep(120)
```

Safe to interrupt — the queue is detached.

`test` (caribbean) is not in `history.csv`: `eval.track_splits` is `[target_test]`, so caribbean
is only scored at the end from `best.pt`. It appears in `metrics.json` and `summarize.py`.

Other checks:

```bash
!cat /content/proj/logs/queue.log            # one line per finished run
!grep "^epoch" /content/proj/logs/coral_rev.log | tail -5
!pgrep -fl "src.train|queue.sh"
```

TensorBoard (renders inline, not as a link):

```python
%load_ext tensorboard
%tensorboard --logdir /content/proj/runs
```

---

## 6. After a disconnect

Nothing is lost — everything is on Drive.

1. Re-run every cell in section 3 (mount, copy crops, clone, pip, symlinks).
2. Re-run cell A (`%%writefile`) and cell B.

`--resume` continues any part-finished run from its `last.pt`, and finished runs restart only
if their folder was deleted. Expect at least one disconnect across a five-run queue.

If a run was interrupted mid-epoch and you would rather restart it clean, delete just that
folder — never one that has a `metrics.json`:

```bash
!find /content/proj/runs -mindepth 2 -maxdepth 2 -type d '!' -exec test -e '{}/metrics.json' ';' -print
```

Check the list, then re-run with `-exec rm -rf '{}' '+'` instead of `-print`.

---

## 7. Reading results

```bash
%cd /content/proj
!python scripts/summarize.py
```

Read in this order:

1. **`bn_only_rev` vs `baseline_rev` on `test`** — how much is free BatchNorm adaptation
   (AdaBN) rather than any alignment loss. Baseline is **0.2808**.
2. **`coral_rev` / `dann_rev` / `cdan_rev` vs `bn_only_rev`** — what the alignment loss itself
   adds. Expect ~0 or negative; this is the third independent replication of that result.
3. **`baseline_dinov2_ft2_rev` vs `baseline_rev`** — do the backbone gain (+0.115 in the
   original direction) and the source gain (+0.067) **stack** on caribbean?

Everything is seed 3 only. Treat differences under ~0.015 on `test` as noise.

To copy results off Drive they are already there; nothing to download.

---

## 8. Gotchas (all of these were hit for real)

| symptom | cause | fix |
|---|---|---|
| run stops at epoch 2, log says `early stop: ... (patience 1)` | `optim.early_stop` in `base.yaml` is **1**, and the field is *patience in epochs*, not a boolean | pass `optim.early_stop=0`, or set it to 0 in the config |
| `SyntaxError: unterminated string literal` on a multi-line `!` cell | `!` sends only the **first** line to the shell; the rest is parsed as Python | use `%%writefile` + a one-line `!`, or `%%bash`, or end every line with `\` |
| `KeyboardInterrupt` in a training log | the run was launched with `!... &`, so it sits in the kernel's process group and dies when a cell is stopped | launch with `subprocess.Popen(..., start_new_session=True)` |
| log shows stale epochs while training continues | Python block-buffers stdout when redirected | `PYTHONUNBUFFERED=1`, or read `history.csv` (flushed every epoch) |
| `ln -sfn` leaves a real directory instead of a symlink | the target path already existed as a real directory, so the link was created *inside* it | `rm -rf` the directory first |
| `ModuleNotFoundError: simsimd` | conda-forge / some pip paths do not pull in `albucore`'s deps | `pip install simsimd stringzilla` |
| albumentations rejects `brightness_limit` etc. | AlbumentationsX 2.2+ renamed every `*_limit` to `*_range`, same import name | pin `albumentations==2.0.8` |
| `TypeError: RNG state must be a torch.ByteTensor` on `--resume` | `map_location=device` moves the RNG state to GPU; `set_rng_state` needs CPU uint8 | already fixed in `train.py` via `_cpu_byte()` — make sure the clone is current |
| a crashed run missing from `summarize.py` | it reads `metrics.json`, written only on a clean finish | use `scripts/progress.py`, which reads `history.csv` |
| cell with `!... &` spins forever | the backgrounded shell holds the cell's stdout open | use the `Popen` launcher |

Colab notes: Python is 3.13 there against 3.10 locally, so check any new script with
`ast.parse(src, feature_version=(3,10))` before committing. `optim.amp: true` is already in
`base.yaml` and is skipped on MPS but **active on CUDA**, so Colab timings are not a like-for-like
GPU comparison with local MPS times.

---

## 9. State as of 2026-11-28 03:30

**Done:** `baseline_rev` seed 3 — source_val 0.5017, target_test 0.6449, **test 0.2808**.
Best epoch 24 of 25, so it is a lower bound (same budget-edge caveat as DINOv2 ft2 in §10.7).

**Running:** the queue in section 4 — resnet `bn_only / coral / dann / cdan`, then the five
DINOv2 ft2 runs, all seed 3, all on `crops/wind_64_rev`.

**Not yet done:**

- seeds 1 and 14 for `baseline_rev` (makes +0.0665 quotable)
- size control: subsample us-south to 31,339 to separate "more data" from "hazard coverage"
- a 50-epoch run to measure what the 25-epoch budget is costing
- push `scripts/swap_domains.py` and `scripts/prior_correction.py` to the repo
