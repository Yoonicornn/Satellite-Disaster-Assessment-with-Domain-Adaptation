# Satellite-Disaster-Assessment-with-Domain-Adaptation

Final project (ECSE552). We classify the damage level of individual buildings from pre- and
post-disaster satellite images (xBD dataset), and test whether unsupervised domain adaptation
helps when the model is moved to a **new geographic region**.

- **Task**: 4-class building damage classification (no-damage, minor, major, destroyed).
- **Domains**: three US/Caribbean regions, all from wind disasters (tornadoes and hurricanes).
- **Adaptation methods**: CORAL, DANN, CDAN, plus a BatchNorm-only control.
- **Backbones**: ResNet-34 (ImageNet) and DINOv2 ViT-S/14 (self-supervised).

For the reasoning behind every decision and all measured numbers, see **[analysis.md](analysis.md)**.

## Short version of the result

All numbers below are **mean over 3 seeds** (1, 3, 14). 78 runs, 33 configurations.

**No domain-adaptation method helped, on either backbone.** Of the 14 method cells in the main
tables, **exactly one beats its own source-only baseline by more than the baseline's seed
spread** — and it is the BatchNorm control, not an alignment loss. Five cells are reliably worse.
CORAL, DANN and CDAN scored at or below the baseline everywhere that matters.

**Two things did help, and neither is a DA method.**

| change | gain on caribbean (`test`) |
|---|---|
| DINOv2 ViT-S/14 instead of ResNet-34 | **+0.116** (25.7x the baseline sd) |
| photometric augmentation, ResNet-34 baseline | **+0.083** (18.3x) |
| photometric augmentation, DINOv2 baseline | +0.022 (1.5x — noise) |
| best DA method, either backbone | at or below baseline |

Best caribbean score is **0.355**, a tie between `baseline_dinov2_ft2_aug` (0.3545 ± 0.0153) and
`coral_dinov2_ft2_aug` (0.3549 ± 0.0081). The tie is the point: adding CORAL to the best
configuration changes it by 0.0004.

For scale, **uniform-random guessing scores macro-F1 ≈ 0.226 on caribbean**. The ResNet baseline
scores 0.2168 — it transfers nothing to the unseen region.

**We beat the paper's method without using any target labels.** Paper 2's recipe (unsharp
preprocessing + supervised fine-tuning on labelled target data) reproduces at 0.3073 ± 0.0115.
Our best label-free configuration is 0.3545, **+0.047**. The unsharp preprocessing on its own is
worth +0.005, i.e. nothing — the paper method's entire gain is the target labels.
[Section 8.8](#88-paper-2s-method-reproduced).

**We now know *why* the DA methods fail, not just that they do.** In the default runs the
DANN/CDAN discriminator sits at chance (domain loss 0.67-0.69 against ln 2 = 0.693) while an
offline probe separates the same features at 0.70-0.75, so the discriminator is too weak and the
features are not aligned. Then we gave it a wider discriminator: alignment improved a lot (probe
0.727 -> 0.629, within 0.05 of the floor it cannot cross) and **caribbean still did not reliably
improve** — on the two cells we ran at 3 seeds the change was −0.015 and +0.013, both inside
their own run-to-run spread, and both stayed below the plain augmented baseline. So the
optimisation failure was real but it was not the thing holding the methods back — the label-shift
ceiling is. analysis.md 10.13 and 10.13a have the numbers.

**The remaining gap is label shift, and it is not reachable without labels.** Correcting the
predicted class priors at inference with the *true* target proportions is worth **+0.033 to
+0.095** on every configuration (median +0.053) — no retraining, it runs on the saved
predictions. Estimating those proportions from the model's own predictions instead gains nothing:
EM-MLLS is positive in 1 of 24 groups and that one is noise. The estimator needs `p(x | y)` to be
domain-invariant, and section 8.4 shows it is not. [Section 8.10](#810-prior-correction-at-inference).

One number from that section is worth stating on its own: **knowing four numbers — the target
class proportions — is worth +0.115 over the paper's full supervised fine-tune on target labels.**

The representation and the input distribution mattered. The alignment objectives did not.

---

## 1. Pipeline

```
geotiffs/            raw xBD download (51 GB)
   |  scripts/create_subset.py          pick one disaster type, merge the xBD folders
   v
xbd_subset/wind/     5 events, full 1024x1024 tiles + 3 CSV manifests
   |  scripts/extract_crops.py          cut one 64x64 crop per building, assign the splits
   v
crops/wind_64/       5 numpy arrays + manifest.csv        <- what training reads
   |  src/train.py                      one method, one seed, one backbone
   v
runs/<group>/seed<N>_<timestamp>/       checkpoints, metrics, predictions, TensorBoard
   |  scripts/watch_runs.py             live view while training
   |  scripts/summarize.py              mean +/- std per configuration
   |  scripts/per_event.py              scores split by event
   |  src/domain_probe.py               how separable the domains are in feature space
   v
notebooks/04_experiment_analysis.ipynb  curves, tables, confusion matrices, prediction figures
```

Crops are cut once (82 seconds) instead of opening two 1024x1024 GeoTIFFs on every sample.

---

## 2. Folder structure

```
Satellite-Disaster-Assessment-with-Domain-Adaptation/
├── configs/
│   ├── base.yaml              shared settings for every run
│   ├── baseline.yaml          method configs, each overrides only what it needs
│   ├── baseline_dinov2.yaml   the DINOv2 backbone
│   ├── bn_only.yaml
│   ├── coral.yaml
│   ├── dann.yaml
│   ├── cdan.yaml
│   ├── oracle.yaml            not used in the final experiment
│   └── event_location.json    event name -> our location label
├── crops/wind_64/             output of extract_crops.py            (git-ignored)
├── geotiffs/                  raw xBD data                          (git-ignored)
├── notebooks/
│   ├── 01_eda.ipynb                    counts, class balance, metadata
│   ├── 02_event_map.ipynb              world map of the events
│   ├── 03_view_crops.ipynb             the crops, by class / domain / event
│   └── 04_experiment_analysis.ipynb    compare runs: curves, tables, errors, figures
├── reports/                   figures and tables for the report
├── runs/                      training outputs                      (git-ignored)
├── scripts/
│   ├── create_subset.py       raw xBD -> xbd_subset/<type>/
│   ├── extract_crops.py       xbd_subset -> crops/<type>_<size>/ + the splits
│   ├── run.sh                 ONE runner; experiments are named presets inside it
│   ├── run_paper2.sh          the two-stage paper-2 pipeline (unsharp -> target fine-tune)
│   ├── summarize.py           runs/*/*/metrics.json -> mean +/- std table
│   ├── per_class.py           per-class F1 for one split, all four classes side by side
│   ├── register.py            experiment register: every run group by family, --missing, --md
│   ├── chance_level.py        random / majority-class macro-F1 floors from the manifest
│   ├── prior_correct.py       label-shift correction at inference, no retraining (8.9)
│   ├── progress.py            per-run state, including runs still training
│   ├── watch_runs.py          live progress of every run
│   └── per_event.py           scores split by event (geography vs hazard)
├── src/
│   ├── config.py              YAML loading, _base_ inheritance, --set overrides
│   ├── config_schema.py       pydantic schema: the only place a config key is allowed
│   ├── metrics.py             macro-F1, per-class F1/recall, confusion matrix
│   ├── train.py               the training loop
│   ├── domain_probe.py        domain separability of a trained run's features
│   ├── algorithms/            one file per training method
│   │   ├── base.py            Algorithm interface + SourceOnly
│   │   ├── bn_only.py         the BatchNorm control
│   │   ├── coral.py
│   │   ├── dann.py
│   │   └── cdan.py
│   ├── data/crops.py          Dataset, augmentation, class weights, split wiring
│   └── models/siamese.py      the shared network, both backbones
├── xbd_subset/wind/           output of create_subset.py            (git-ignored)
├── analysis.md                decisions, measurements and findings
├── EXPERIMENTS.md             design register: what each run family tests, confidence per cell
└── README.md
```

**Keep out of git**: `geotiffs/`, `xbd_subset/`, `crops/`, `runs/`.

All commands are run **from the project root**.

---

## 3. Environment

Conda environment `ecse552`, Python 3.10.

```bash
conda create -n ecse552 python=3.10
conda activate ecse552
conda install -c conda-forge pytorch torchvision rasterio scikit-learn pandas matplotlib \
                             pyyaml pydantic tqdm tensorboard plotly nbformat ipykernel timm
```

Install **everything from conda-forge**, including PyTorch. Mixing a pip `torch` with
conda-forge packages gives `OMP: Error #15` on macOS, because each ships its own OpenMP runtime.

`timm` is needed only for the DINOv2 backbone. It downloads the weights from HuggingFace on
first use (88 MB for ViT-S/14) and caches them.

**Augmentation needs albumentations, and there are two traps.**

```bash
conda install -c conda-forge albumentations        # gives 2.0.8
python -m pip install --no-deps simsimd stringzilla
python -c "import albumentations as A; print(A.__version__)"   # want 2.0.8
```

1. The conda-forge package does **not** pull in `simsimd` and `stringzilla`, which `albucore`
   imports. Without them `import albumentations` fails with `ModuleNotFoundError: simsimd`.
   Both are dependency-free wheels, so pip is safe here.
2. Pin **2.0.8**. The PyPI `albumentations` package stops there; the 2.2+ line ships as a
   separate package, **AlbumentationsX**, which installs under the same import name and renamed
   every `*_limit` argument to `*_range` with no deprecation. `build_albumentations()` raises a
   clear error if it sees 2.2+ rather than failing mid-epoch.

---

## 4. Getting the data

Source: <https://xview2.org/dataset> ("Full datasets with GEOTIFF metadata").

1. Download the 6 parts (~51 GB compressed) and verify each one:
   ```bash
   shasum -a 1 <file>      # compare with the SHA1 on the website
   ```
2. Merge and extract:
   ```bash
   cat xview2_geotiff.tgz.part-a? > xview2_geotiff.tgz
   tar -xvzf xview2_geotiff.tgz
   ```
3. Put the resulting `geotiffs/` in the project root. It holds `tier1`, `tier3`, `test` and
   `hold`, each with `images/` (GeoTIFF) and `labels/` (JSON).

File names are `<event>_<number>_<pre|post>_disaster.<tif|json>`. The damage label is the
`subtype` field in the **post-disaster JSON only**. Values: `no-damage`, `minor-damage`,
`major-damage`, `destroyed`, `un-classified`.

---

## 5. Running the pipeline

### Step 1 — build the subset (once)

```bash
python scripts/create_subset.py --disaster-type wind --location-map configs/event_location.json
```

### Step 2 — cut the crops and fix the splits (once)

```bash
python scripts/extract_crops.py --seed 8 --dry-run     # check the split balance
python scripts/extract_crops.py --seed 8               # the real run, ~82 s
```

Produces `crops/wind_64/` with five splits:

| Split          | Buildings | Used in training | Role                                           |
| -------------- | --------- | ---------------- | ---------------------------------------------- |
| `source_train` | 31,339    | yes, labelled    | training data                                  |
| `source_val`   | 5,699     | no               | picks the best epoch, never uses target labels |
| `target_train` | 41,272    | yes, unlabelled  | target batches for bn_only / CORAL / DANN / CDAN |
| `target_test`  | 7,920     | no               | evaluation only — the main result              |
| `test`         | 22,617    | no               | caribbean, held out, hardest case              |

Counts are after the Dataset drops 69 crops that are more than half no-data pixels.
The split is **fixed for every run**; `run.seed` changes only the model init and data order.

### Step 3 — train

`scripts/run.sh` is the only runner. Experiments are named presets inside it, so adding one is a
few lines in that file rather than a new script.

```bash
bash scripts/run.sh                       # list the experiments
bash scripts/run.sh aug_all --plan        # print the plan and the time estimate, run nothing
nohup caffeinate -i bash scripts/run.sh aug_all > logs/aug_all.log 2>&1 &
```

`bash scripts/run.sh` with no argument lists them all; this is that list.

| preset | what | runs |
|---|---|---|
| `grid` | the original grid, paper defaults, 3 seeds | 15 |
| `aug_all` | every method + augmentation, both backbones | 10 |
| `aug_r34` / `aug_dinov2` | same, one backbone only | 5 each |
| `aug_baselines` | baseline + augmentation, both backbones | 2 × seeds |
| `aug_strength` | mild vs strong photometric, ResNet baseline | 2 × seeds |
| `da_default` | CORAL/DANN/CDAN at the configs' defaults | 6 |
| `da_default_r34` | same, ResNet-34 only | 3 |
| `lambda_x2` / `lambda_x2_r34` | CORAL/DANN/CDAN at 2x the default lambda | 6 / 3 |
| `highlambda` | CORAL/DANN/CDAN at 5x the default lambda | 6 |
| `disc_strong` | DANN/CDAN, strong discriminator + aug (analysis.md 10.13a) | 4 |
| `disc_strong_r34` | same, ResNet-34 only | 2 |
| `paper2` / `paper2_r34` | unsharp + supervised target fine-tune (8.8) | 4 / 3 |

The paper-2 comparison also exists as a standalone script, which is what we used, because stage 2
has to start from stage 1's checkpoint and selects on `target_val`:

```bash
SEED=3 nohup caffeinate -i bash scripts/run_paper2.sh > logs/paper2_s3.log 2>&1 &
```

It skips any stage that already has a `metrics.json` for that seed, and it sets
`optim.early_stop=0` explicitly rather than inheriting it — which matters, because inheriting it
is exactly how three runs got silently truncated once (analysis.md 14).

Knobs: `SEEDS="1 3 14"`, `EPOCHS=25`, `EXTRA="key=value"`, `SKIP_DONE=0`, `RESUME=1`,
`WITH_AUG=1|mild` (adds augmentation to any preset and suffixes the run group so it never
lands in the same folder as the un-augmented twin).

The queue runs the cheap backbone first and skips any run that already has a `metrics.json`, so
an interrupted night leaves a complete comparison and re-running the same command resumes.
`RESUME=1` continues a part-finished run from its `last.pt` instead of restarting it.

A DINOv2 run (note the `run.group`, so it does not mix with the ResNet runs):

```bash
python -m src.train --config configs/baseline_dinov2.yaml \
  --set run.seed=3 model.trainable_blocks=2 run.group=baseline_dinov2_ft2
```

| Flag                      | Meaning                                                 |
| ------------------------- | ------------------------------------------------------- |
| `--set key.sub=value ...` | override config values (one `--set`, all keys after it) |
| `--resume`                | continue the latest run of this method and seed         |
| `--overwrite`             | delete a run folder of the same name and start again    |
| `--device cpu\|mps\|cuda` | default `auto`: cuda, then mps, then cpu                |

Useful model overrides:

| Key                      | Meaning                                                           |
| ------------------------ | ----------------------------------------------------------------- |
| `model.backbone`         | `resnet34` or `dinov2_vits14` / `dinov2_vitb14`                   |
| `model.input_size`       | resize before the encoder; DINOv2 needs a multiple of 14          |
| `model.trainable_blocks` | `-1` whole encoder, `0` frozen, `n` last n blocks                 |

Check a config without training:

```bash
python -m src.config --config configs/cdan.yaml --set run.seed=1
```

### Step 4 — monitor

```bash
python scripts/progress.py            # one row per run: epoch, done/running/stalled, best so far
python scripts/watch_runs.py          # live table, refreshes every 30 s
tensorboard --logdir runs --port 6007
```

Both read `history.csv`, so they are not affected by the stdout buffering that makes a redirected
log lag behind. Use `progress.py` while runs are still going — `summarize.py` reads
`metrics.json`, which is only written when a run **finishes**, so an in-flight or crashed run is
simply absent from its table.

To stop a queue, kill the script first or it will immediately start the next run:

```bash
pkill -f "scripts/run.sh" && pkill -f "src.train" && pkill -f caffeinate
pgrep -fl "src.train|scripts/run.sh|caffeinate" || echo "all stopped"
```

### Step 5 — read the results

```bash
python scripts/summarize.py --csv results.csv
```

One row per **run group**, so different configurations are never averaged together. It also
prints the `baseline -> bn_only -> coral/dann` decomposition for the ResNet grid.

```bash
python scripts/per_event.py                      # geography vs hazard type
python -m src.domain_probe --run runs/baseline/seed3_* --pairs source_train:target_train
```

Then open `notebooks/04_experiment_analysis.ipynb` for curves, confusion matrices and
prediction figures.

---

## 6. The runs

| Config             | Sees target images | Target loss        | Target labels | Role                    |
| ------------------ | ------------------ | ------------------ | ------------- | ----------------------- |
| `baseline`         | no                 | —                  | no            | the number to beat      |
| `bn_only`          | yes                | **zero**           | no            | control: BatchNorm only |
| `coral`            | yes                | covariance match   | no            | unsupervised DA         |
| `dann`             | yes                | adversarial        | no            | unsupervised DA         |
| `cdan`             | yes                | conditional adv.   | no            | unsupervised DA         |

`bn_only` exists because CORAL and DANN forward target batches in train mode, which updates
every BatchNorm layer's running statistics with target data. That is free adaptation (AdaBN)
and has nothing to do with their loss. The control forwards the same batches and adds a loss of
zero, so the two effects can be told apart:

```
baseline -> bn_only      what BatchNorm adaptation is worth on its own
bn_only  -> coral/dann   what the alignment loss actually adds
```

**A ViT needs no such control.** DINOv2 normalises with LayerNorm, which keeps no running
statistics, so nothing adapts for free there.

`oracle` (trained on labelled target data) was dropped. Its config is still in the repo.

---

## 7. Outputs of a run

| File                      | Contents                                                      |
| ------------------------- | ------------------------------------------------------------- |
| `config.yaml`             | the resolved config, for reproducing the run                  |
| `best.pt`                 | best epoch on `source_val` macro-F1                           |
| `last.pt`                 | written every epoch; what `--resume` reads                    |
| `history.csv`             | one row per epoch                                             |
| `metrics.json`            | final numbers for all three splits, backbone, timing          |
| `predictions_<split>.csv` | per-building prediction and class probabilities               |
| `tb/`                     | TensorBoard event file                                        |

Primary metric is **macro-F1**, because 74 % of the source buildings are no-damage and plain
accuracy would reward a model that ignores the damaged classes.

---

## 8. Results

**Setup.** 25 epochs, best checkpoint on `source_val` macro-F1, never on target labels.
Crops 64x64, stratified group split with seed 8, bottleneck 256, batch 128, weighted
cross-entropy, AdamW. DINOv2 runs resize crops to 126x126 inside the encoder. Sections 8.1-8.6
are **without** photometric augmentation; 8.7 adds it; 8.8 is the paper-2 comparison; 8.9 the strong discriminator.

**Every number in the main tables is mean ± std over 3 seeds (1, 3, 14).** The only single-seed
numbers in this repo are the lambda and discriminator ablations, and they are labelled where they
appear.

**Chance level matters here.** Uniform-random guessing scores macro-F1 ≈ 0.226 on the caribbean
split, and always predicting minor-damage scores 0.176 (`python scripts/chance_level.py`). A
caribbean score near 0.22 means the model transferred nothing.

Regenerate with `python scripts/summarize.py`.

**Read 8.4 first.** The aggregate tables below average two very different kinds of shift;
8.4 pulls them apart and is the result worth quoting.

### 8.1 Backbones — macro-F1, mean ± std over 3 seeds (1, 3, 14)

| Configuration | source_val (us-central) | target_test (us-south) | test (caribbean) |
|---|---|---|---|
| ResNet-34, fine-tuned | 0.7116 ± 0.0039 | 0.5335 ± 0.0035 | 0.2168 ± 0.0045 |
| ResNet-34, frozen | 0.6103 ± 0.0037 | 0.4419 ± 0.0037 | 0.2113 ± 0.0013 |
| DINOv2 ViT-S/14, frozen | 0.7124 ± 0.0074 | 0.5133 ± 0.0026 | **0.3422** ± 0.0106 |
| **DINOv2 ViT-S/14, last 2 blocks** | **0.7553** ± 0.0046 | **0.5572** ± 0.0051 | 0.3323 ± 0.0151 |

DINOv2 with the last two blocks fine-tuned beats the ResNet baseline on **every** split:

| split | gain | in units of the ResNet baseline's sd |
|---|---|---|
| source_val | +0.0437 | 11.2× |
| target_test | +0.0237 | 6.8× |
| test | +0.1155 | 25.7× |

The frozen-ResNet row is the control that rules out "freezing is what helped" — freezing a
ResNet makes everything worse (−0.101, −0.092, −0.006). Frozen against frozen, DINOv2 beats
ResNet by **+0.102, +0.071 and +0.131**.

Worth knowing before reading 8.2 and 8.3: DINOv2's features are **more** domain-separable than
ResNet-34's (probe 0.766 vs 0.750, analysis.md 10.11) and still transfer +0.116 better.
Separability and transfer are not the same quantity.

### 8.2 Domain adaptation on ResNet-34 — mean ± std over 3 seeds

| Method | source_val | target_test | test |
|---|---|---|---|
| baseline | 0.7116 ± 0.0039 | 0.5335 ± 0.0035 | 0.2168 ± 0.0045 |
| **bn_only (control)** | **0.7207** ± 0.0028 | **0.5350** ± 0.0024 | **0.2356** ± 0.0080 |
| CORAL | 0.7166 ± 0.0030 | 0.5317 ± 0.0030 | 0.2235 ± 0.0105 |
| DANN | 0.7130 ± 0.0028 | 0.5320 ± 0.0042 | 0.2274 ± 0.0084 |
| CDAN | 0.6910 ± 0.0068 | 0.5067 ± 0.0041 | 0.2083 ± 0.0052 |

What each part contributes, against the baseline's own seed-to-seed spread:

| Split | baseline sd | BatchNorm (baseline → bn_only) | CORAL loss (bn_only → coral) | DANN loss (bn_only → dann) | CDAN loss (bn_only → cdan) |
|---|---|---|---|---|---|
| source_val | 0.0039 | **+0.0091** above noise | −0.0041 worse | −0.0077 worse | **−0.0297** worse |
| target_test | 0.0035 | +0.0015 within noise | −0.0033 within noise | −0.0030 within noise | **−0.0283** worse |
| test | 0.0045 | **+0.0188** above noise | −0.0121 worse | −0.0082 worse | **−0.0273** worse |

On `source_val` and `test` the separation is complete, not just a difference of means — every
`bn_only` seed beats every `baseline` seed.

CDAN is below the plain baseline on all three splits, and on `test` the gap is 1.9x the
baseline's sd. It is the worst method on this backbone.

### 8.3 Domain adaptation on DINOv2 — mean ± std over 3 seeds

σ is the DINOv2 ft2 baseline's own spread on that split.

| Method | source_val | target_test | test |
|---|---|---|---|
| baseline | 0.7553 ± 0.0046 | **0.5572** ± 0.0051 | **0.3323** ± 0.0151 |
| CORAL | **0.7590** ± 0.0040 (+0.8σ) | 0.5361 ± 0.0138 (**−4.1σ**) | 0.3236 ± 0.0163 (−0.6σ) |
| DANN | 0.7471 ± 0.0012 (−1.8σ) | 0.5471 ± 0.0059 (**−2.0σ**) | 0.2933 ± 0.0052 (**−2.6σ**) |
| CDAN | 0.7476 ± 0.0023 (−1.7σ) | 0.4980 ± 0.0050 (**−11.6σ**) | 0.3130 ± 0.0086 (−1.3σ) |

No method beat the baseline on either domain-shifted split. CORAL edges past it on `source_val`,
which is the split that does not matter. CDAN — the method designed for differing class
conditionals — is again the worst on `target_test`. This replicates the ResNet result on a
completely different backbone with no BatchNorm confound, which makes the finding much stronger
than a single-backbone result would be.

**There is no `bn_only` row here on purpose.** A ViT normalises with LayerNorm, which keeps no
running statistics, so `bn_only` is a *no-op* on DINOv2 — it forwards target batches and returns
loss 0, leaving the model identical to the baseline apart from the random-number stream. We ran
one before noticing (`bn_only_dinov2_ft2_aug`, caribbean 0.3778, 1 seed) and it is excluded from
every table. See analysis.md 7.4.

**Two single-seed results that seeding killed.** When this table was seed 3 only, CORAL read
0.3370 on caribbean (above the baseline) and a CDAN run at 5x lambda read 0.3498 (the best DA
number we had). With three seeds both are below the baseline. This is the cheapest demonstration
in the project of why single seeds were not enough.

### 8.4 Domain gap — is it region or hazard?

The aggregate gap, for reference:

| Configuration | source → target | source → test |
|---|---|---|
| ResNet-34 baseline | −0.1781 (−25.0 %) | −0.4948 (−69.5 %) |
| ResNet-34 bn_only | −0.1857 (−25.8 %) | −0.4851 (−67.3 %) |
| DINOv2 frozen | −0.1992 (−28.0 %) | −0.3703 (−52.0 %) |
| DINOv2 ft2 | −0.1981 (−26.2 %) | −0.4230 (−56.0 %) |

**But these averages hide what is actually going on.** `scripts/per_event.py` scores
`target_test` separately for its two events — `tuscaloosa-tornado` (different state, same
hazard) and `hurricane-michael` (different state, different hazard). Re-run that script after
adding runs; the numbers below are from the baseline and DINOv2 ft2 means, which have not
changed. With `source_val` and the
caribbean `test` split that gives a near-factorial design. Every cell except `source_val` is
out-of-domain for the baseline, which never sees target images.

| region | hazard | ResNet-34 | DINOv2 ft2 |
|---|---|---|---|
| us-central | tornado | 0.7116 | 0.7553 |
| us-south | tornado (tuscaloosa) | 0.7128 | 0.7708 |
| us-south | hurricane (michael) | 0.4457 | 0.4462 |
| caribbean | hurricane (matthew) | 0.2168 | 0.3323 |

Each effect, with the other factor held fixed:

| effect | ResNet-34 | DINOv2 ft2 |
|---|---|---|
| geography, small — us-central → us-south, both tornado | +0.0012 | +0.0155 |
| **hazard** — tornado → hurricane, both us-south | **−0.2671** | **−0.3246** |
| **geography, large** — us-south → caribbean, both hurricane | **−0.2289** | **−0.1139** |

**1. Geographic shift between US states is nil.** Missouri/Oklahoma → Alabama costs +0.001 —
the baseline scores the same on a region it has never seen as on its own validation split. The
−0.178 aggregate gap above is entirely `hurricane-michael`.

**2. Hazard and large-scale geography both matter, by similar amounts.** −0.267 for changing
hazard inside the US, −0.229 for changing country at fixed hazard.

**3. The backbone fixed geography, not hazard.**

| effect | DINOv2 − ResNet |
|---|---|
| geography, small | +0.0143 |
| **geography, large** | **+0.1150** |
| hazard | **−0.0575** |

DINOv2's whole +0.116 on caribbean is geographic robustness; on the hazard axis it is slightly
*worse* than ResNet.

**4. Nothing improved the hurricane event.** Across every 3-seed configuration on both backbones
the best score on `michael` is 0.4462 against the baseline's 0.4457 — a difference of +0.0005.
One single-seed run (`coral_r34_lam200`) reaches 0.4559, but it is unreplicated and is worse than
default CORAL on caribbean; see analysis.md 10.2.

**5. Everything that helped made the hazard gap wider.** The tornado−hurricane difference inside
`target_test`:

| configuration | gap | vs the baseline's gap |
|---|---|---|
| baseline_frozen_r34 *(worst model)* | +0.2474 | −0.0198 |
| baseline | +0.2672 | — |
| baseline + aug | +0.3018 | **+0.0346** |
| DINOv2 ft2 | +0.3246 | **+0.0574** |
| DINOv2 ft2 + aug *(best model)* | +0.3420 | **+0.0748** |

Monotone in how good the configuration is. Every improvement lands on the tornado event and none
reaches the hurricane event, so the better the model the more lopsided it is — they are all
solving the same part of the problem.

**6. Alignment lands above the baseline where there is no shift and below it where there is.** On
DINOv2, 3 seeds, sd against the baseline's own per-event spread:

| method | tuscaloosa (small shift) | michael (large shift) |
|---|---|---|
| CORAL | +0.0023 (0.5 sd) | −0.0142 (1.5 sd) |
| DANN | +0.0089 (1.9 sd) | −0.0042 (0.5 sd) |
| CDAN | +0.0031 (0.7 sd) | **−0.0489 (5.3 sd)** |

All three up on tuscaloosa and all three down on michael, but only CDAN's michael loss clears the
noise band. Two opposite effects averaging out is why the aggregate DA numbers looked like flat
noise.

**7. Augmentation has opposite signs on the two events too.** `baseline_aug` gains +0.0219 on
tuscaloosa and loses −0.0128 on michael; on DINOv2 it is flat on tuscaloosa and loses −0.0189 on
michael. That is why 8.7's aggregate `target_test` column looks like noise on ResNet and is
reliably negative on DINOv2.

**Caveats.** `hurricane-matthew` is the only non-US wind event in xBD, so the −0.229 geographic
effect rests on one event. "Geography, large" bundles country, building materials, building
size (23 px against 41 px), varying GSD and a very different label distribution — realistic
regional transfer, not a pure coordinate change. Two cells of the design do not exist in xBD's
wind data: us-central hurricane and caribbean tornado.

### 8.5 The caribbean failure

Predicted class shares against the truth, on `test` (22,617 buildings):

| Class | Actual | baseline | coral_aug | dann_aug | bn_only_aug | finetune_unsharp |
|---|---|---|---|---|---|---|
| no-damage | 17.9 % | 27.1 % | 18.0 % | 23.0 % | 20.0 % | 20.6 % |
| minor-damage | **54.5 %** | **5.3 %** | 6.4 % | 8.8 % | 9.5 % | **19.2 %** |
| major-damage | 12.0 % | 3.6 % | 11.7 % | 14.9 % | 19.7 % | 11.2 % |
| destroyed | **15.6 %** | **64.0 %** | 63.9 % | 53.3 % | 50.8 % | 49.0 % |

The baseline calls two-thirds of the island destroyed when a sixth of it is, and almost never
predicts minor-damage when it is the majority class. Every configuration under-predicts
minor-damage by at least 3x. The closest is `finetune_unsharp` at 19.2 %, and it is the only run
that has seen target labels — the target's class balance is not learnable from unlabelled images.

**Per-class F1 on caribbean, 3 seeds:**

| Configuration | no-damage | minor | major | destroyed | macro |
|---|---|---|---|---|---|
| baseline | 0.303 | **0.115** | 0.106 | 0.344 | 0.217 |
| bn_only_aug | 0.354 | 0.220 | 0.239 | 0.400 | 0.303 |
| finetune_unsharp *(uses target labels)* | 0.326 | **0.323** | 0.203 | 0.377 | 0.307 |
| baseline_dinov2_ft2_aug | **0.370** | 0.271 | **0.252** | **0.525** | **0.354** |

Of the 6,326 buildings that **every one of the 33 configurations** gets wrong, **5,315 are
minor-damage** — 84 % of that set.

### 8.6 Error overlap on `test` — the gains are churn

One run per configuration (best seed on `target_test`), same 22,617 buildings:

| Configuration | correct | accuracy | fixed | broken | net |
|---|---|---|---|---|---|
| baseline | 5,575 | 0.2465 | — | — | — |
| CORAL | 5,707 | 0.2523 | 1,042 | 910 | **+132** |
| DANN | 5,686 | 0.2514 | 1,013 | 902 | **+111** |
| CDAN | 5,107 | 0.2258 | 907 | 1,375 | **−468** |
| baseline_aug | 7,159 | 0.3165 | 2,437 | 853 | +1,584 |
| finetune_unsharp | 7,586 | 0.3354 | 3,926 | **1,915** | +2,011 |
| coral_dinov2_ft2_aug | 8,238 | 0.3642 | 3,954 | 1,291 | **+2,663** |

Every configuration wrong: 6,326 (28.0 %). Every configuration right: 1,104 (4.9 %).

CORAL's +132 after fixing 1,042 and breaking 910 is a 1.15:1 ratio — churn, not adaptation. CDAN
is actively negative. Compare `baseline_aug` at 2.9:1 and `coral_dinov2_ft2_aug` at 3.1:1, which
are real changes to what the model gets right.

### 8.7 Augmentation

Added after the tables above. Geometric augmentation was always on; this adds **photometric**
augmentation (brightness/contrast, hue/saturation/value, gamma, blur, noise, coarse dropout) with
**one shared random draw for the pre/post pair**, so the two crops stay aligned. See analysis.md
4.3 for the settings and 10.12 for the full result.

All cells are **3 seeds**. The sd columns are the matching un-augmented baseline's own spread.

**Effect of augmentation (augmented − un-augmented), same method:**

| method | source_val | target_test | test (caribbean) |
|---|---|---|---|
| ResNet baseline | +0.0068 | +0.0046 | **+0.0825** (18.3 sd) |
| ResNet bn_only | −0.0105 | −0.0042 | **+0.0676** (15.0 sd) |
| ResNet CORAL | −0.0041 | +0.0039 | **+0.0507** (11.3 sd) |
| ResNet DANN | −0.0102 | +0.0017 | **+0.0638** (14.2 sd) |
| ResNet CDAN | +0.0001 | +0.0139 | **+0.0586** (13.0 sd) |
| DINOv2 baseline | −0.0055 | −0.0105 | +0.0222 (1.5 sd) |
| DINOv2 CORAL | −0.0090 | +0.0001 | +0.0313 (2.1 sd) |
| DINOv2 DANN | +0.0064 | +0.0068 | +0.0122 (0.8 sd) |
| DINOv2 CDAN | −0.0037 | +0.0014 | +0.0175 (1.2 sd) |

**On ResNet-34 it is the second-largest effect in the project; on DINOv2 it is noise.** Every
ResNet row gains 11–18 seed-widths on caribbean; every DINOv2 row is at or below 2.1 sd.

Caribbean is the split with the largest appearance shift, and photometric augmentation buys
robustness to appearance — but DINOv2 already has that robustness (its whole +0.116 is the
large-scale-geography axis). So **augmentation and the backbone are two routes to the same fix**,
and the second adds little after the first: ResNet+aug 0.2993, DINOv2 no aug 0.3323, DINOv2+aug
0.3545.

*(An earlier version of this file had every augmented run at seed 3 and read the DINOv2 gain as
+0.0430 at 3 sd, i.e. real. With all three seeds it is +0.0222 at 1.5 sd.)*

**Ranked on caribbean, 3 seeds, each against its own augmented baseline:**

| ResNet-34 | test | vs base | | DINOv2 ft2 | test | vs base |
|---|---|---|---|---|---|---|
| bn_only_aug | **0.3032** ± 0.0019 | +0.0039 | | coral_aug | **0.3549** ± 0.0081 | +0.0004 |
| baseline_aug | 0.2993 ± 0.0115 | — | | baseline_aug | 0.3545 ± 0.0153 | — |
| dann_aug | 0.2912 ± 0.0040 | −0.0081 | | cdan_aug | 0.3305 ± 0.0139 | −0.0240 |
| coral_aug | 0.2742 ± 0.0072 | −0.0251 | | dann_aug | 0.3055 ± 0.0077 | −0.0490 |
| cdan_aug | 0.2669 ± 0.0092 | −0.0324 | | | | |

Plain baseline + augmentation tops both backbones, tied with `bn_only` on ResNet and with CORAL
on DINOv2. Every other alignment method makes it worse. Same ordering as the un-augmented
results, so augmentation did not change the conclusion about DA — it raised the floor underneath
it.

**The best caribbean score is 0.355**, a tie between `coral_dinov2_ft2_aug` (0.3549 ± 0.0081) and
`baseline_dinov2_ft2_aug` (0.3545 ± 0.0153). A 0.0004 difference means CORAL contributed
nothing.

### 8.8 Paper 2's method, reproduced

Paper 2's "domain adaptation" is **supervised fine-tuning on labelled target data**, so it is not
an unsupervised result. We reproduced it as a two-stage pipeline (`scripts/run_paper2.sh`) to see
how our label-free runs compare. 3 seeds each.

| Stage | Run | source_val | target_test | test (caribbean) |
|---|---|---|---|---|
| — | our baseline | 0.7116 ± 0.0039 | 0.5335 ± 0.0035 | 0.2168 ± 0.0045 |
| 1 | `src_unsharp` — unsharp preprocessing only | 0.7108 ± 0.0046 | 0.5272 ± 0.0066 | 0.2220 ± 0.0024 |
| 2 | `finetune_unsharp` — + target fine-tune | 0.6625 ± 0.0077 | 0.5036 ± 0.0056 | **0.3073** ± 0.0115 |

- **The unsharp preprocessing contributes nothing**: +0.0052 on caribbean, 1.2 sd. The paper's own
  margin for it was +0.0036 from single runs, so we agree on the size — it is just that at that
  size it is noise, and we have the seeds to say so.
- **The whole gain is the target labels**: +0.0853 from stage 1 to stage 2, 7.4x the fine-tuned
  run's own spread.
- **It pays for it elsewhere**: the lowest `source_val` of any fine-tuned run, and −0.030 on
  `target_test` against our baseline. It also selects its checkpoint on `target_val`, so its model
  selection uses target labels too.

**Our best label-free configuration beats it:**

| | caribbean | uses target labels |
|---|---|---|
| paper 2, reproduced | 0.3073 ± 0.0115 | **yes**, training *and* checkpoint selection |
| `baseline_dinov2_ft2_aug` | **0.3545** ± 0.0153 | no |
| `coral_dinov2_ft2_aug` | **0.3549** ± 0.0081 | no |

+0.047, which is 4.1 of the paper method's own seed spread. A better representation plus
photometric augmentation, with no target labels at all, beats unsharp preprocessing plus
supervised target fine-tuning.

**Where the paper method genuinely wins:** minor-damage F1 of 0.323, the best of anything we
trained (8.5). Target labels are how you learn the target's class balance, and nothing
unsupervised recovered it.

### 8.9 Strong discriminator — alignment improved, accuracy did not

8.3 and analysis.md 10.13 show the DANN/CDAN discriminator sitting at chance while an offline
probe separates the same features at 0.70-0.75, so we gave it a wider one. **The two ResNet-34
cells are 3 seeds; the two DINOv2 cells are 1 seed each.**

**It aligned the features** — the probe drops, substantially on DINOv2 (seed-3 checkpoints on
both sides, so like-for-like):

| run | probe, default | probe, discC |
|---|---|---|
| dann_dinov2_ft2_aug | 0.727 | **0.629** |
| cdan_dinov2_ft2_aug | 0.717 | **0.670** |
| cdan_aug | 0.722 | 0.710 |
| dann_aug | 0.698 | 0.705 |

0.629 is the best-aligned model in the project — only 0.050 above the 0.579 floor that cannot be
crossed without destroying the class information.

**It did not improve caribbean:**

| run | default | discC | change | |
|---|---|---|---|---|
| dann_aug | 0.2912 ± 0.0040 | 0.2763 ± 0.0143 | −0.0149 | 1.0 sd — noise |
| cdan_aug | 0.2669 ± 0.0092 | 0.2802 ± 0.0116 | +0.0133 | 1.1 sd — noise |
| dann_dinov2_ft2_aug | 0.3055 ± 0.0077 | 0.3211 | +0.0156 | *1 seed* |
| cdan_dinov2_ft2_aug | 0.3305 ± 0.0139 | 0.3234 | −0.0071 | *1 seed* |

Neither seeded cell reaches the plain augmented baseline (0.2993 ± 0.0115). **We cut domain
separability almost to its floor and the unseen-region score did not move** — the label-shift
ceiling measured rather than cited, and the answer to "did you just not train it hard enough".
Full detail in analysis.md 10.13a.

### 8.10 Prior correction at inference

`scripts/prior_correct.py` — no training, rescales the probabilities already in
`predictions_*.csv` by the ratio of the priors and re-scores. Full analysis in analysis.md 10.16.

```bash
python scripts/prior_correct.py --all --split test --pi-model source
```

| group | before | oracle *(uses target labels)* | em *(label-free)* |
|---|---|---|---|
| baseline | 0.2168 ± 0.0045 | **0.2750** (+0.0582) | 0.1505 (−0.0663) |
| baseline_dinov2_ft2_aug | 0.3545 ± 0.0153 | **0.4085** (+0.0540) | 0.3233 (−0.0312) |
| cdan_dinov2_ft2_aug | 0.3305 ± 0.0139 | **0.4219** (+0.0914) | 0.3226 (−0.0079) |
| finetune_unsharp | 0.3073 ± 0.0115 | 0.3112 (**+0.0040**) | 0.2524 (−0.0549) |

**The headroom is real: +0.033 to +0.095 across all 24 three-seed groups, median +0.053.**

**The one group with nothing to gain is the one that already used target labels.**
`finetune_unsharp` gains +0.0040, last of 24. It was fine-tuned on labelled target data, so it has
already absorbed the target prior. The configuration that should show no gain shows no gain —
that is what tells us the oracle number measures the label-shift gap and nothing else.

**But the headroom cannot be reached without labels.** EM-MLLS is positive in 1 of 24 groups and
that one is 0.6 sd (noise); BBSE is near-zero on DINOv2 and negative elsewhere. The script was
validated on synthetic data with label shift only, where EM recovers the prior to 0.055
total-variation error; on the real runs it is 0.659, because it amplifies the model's existing
bias toward `destroyed` instead of correcting it. **That is a measurement of the label-shift
assumption being violated** — consistent with 8.4, where the hazard effect (−0.267) says
hurricane-damaged buildings genuinely look different, not just occur in different proportions.

**Four numbers beat full target supervision.** Both rows use target information:

| | target information used | caribbean |
|---|---|---|
| paper 2 (`finetune_unsharp`) | every target label, training *and* checkpoint selection | 0.3073 |
| `cdan_dinov2_ft2_aug` + oracle prior | **4 numbers** — the class proportions | **0.4219** |

### 8.11 Timing

25 epochs on an Apple Silicon Mac (MPS), batch 128:

| Configuration | minutes/run |
|---|---|
| ResNet-34 baseline | 26 |
| ResNet-34 bn_only | 33 |
| ResNet-34 coral / dann | 48 |
| DINOv2 frozen @126 | 71 |
| DINOv2 ft2 @126 | 87 |
| DINOv2 ft2 + coral / dann / cdan | 152–154 |

---

## 9. Status

**Done**: subset creation, crops and splits, Dataset, five algorithms, two backbones, training
loop with checkpoints and resume, evaluation with per-building predictions, the ResNet grid,
DINOv2 backbone runs, DINOv2 DA runs, CDAN, the high-lambda runs, photometric augmentation,
**3 seeds for every configuration in the main tables (78 runs, 33 groups)**, the frozen-feature
probe study on the final checkpoints, the mechanism diagnosis and checkpoint-selection control
(analysis.md 10.13-10.14), the **strong-discriminator study** (10.13a), the **paper-2
reproduction** (8.8), aggregation and monitoring scripts, the experiment register, analysis
notebook.

Three earlier open items are now closed, and two of them changed a conclusion:

- Seeding the augmented runs showed the DINOv2 augmentation gain is noise, not +0.043 (8.7).
- Seeding the DINOv2 DA runs removed the two cells that looked like wins (8.3).
- The stronger discriminator aligned the features much better and still did not improve
  caribbean, which moves the explanation from "we never aligned them" to the label-shift ceiling
  (analysis.md 10.13a).

**Open**, in order of value per hour:

- [x] **Prior correction at inference** — done (8.9). The miscalibration in 8.5 is worth +0.053
      median with the true target prior, and nothing at all with an estimated one.
- [ ] **Seed ensemble.** Average the softmax of the three DINOv2 ft2 seeds. No training —
      the `predictions_*.csv` are already on disk. This is what the xView2 winners did.
- [ ] **Seeds for the two DINOv2 `discC` runs** (analysis.md 10.13a). The ResNet pair is now 3
      seeds and both came back as noise; `dann_dinov2_ft2_aug_discC` is the one still carrying
      weight. ~5 h on this hardware.
- [ ] Add `test` to `eval.track_splits` so the caribbean curve is recoverable per epoch; right
      now only `target_test` is logged every epoch. Cheap, but needs a re-run to be useful.
- [ ] **DINOv2 at 224 on Colab.** We run at 126 (81 patch tokens); DINOv2 was trained at 224
      (256 tokens). The biggest untried lever, but it needs a GPU. Our DINOv2 numbers are a lower
      bound until then.
- [ ] A milder photometric setting (`WITH_AUG=mild`): `CoarseDropout` at p=0.2 can erase the roof
      damage that carries the label on a 64 px crop.
- [ ] Optional ablations: `fusion=concat`, `class_weights=sqrt`, `vit_pool=cls`.
