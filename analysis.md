# Build notes: decisions, measurements and findings

Working notes for the ECSE552 project _Satellite Disaster Assessment with Domain Adaptation_.
The README says **how** to run things. This file says **why** everything is the way it is, and
records the numbers we measured so we do not have to rediscover them.

Last updated: 2026-12-07. Every configuration in the main tables now has 3 seeds (1, 3, 14),
and the paper-2 comparison runs are in. The single-seed numbers that remain are the
lambda / discriminator ablations, and they are labelled as such.

---

## 1. Project in one paragraph

Train a building-damage classifier on labelled buildings from one region, measure how much it
loses on a different region, then test whether unsupervised domain adaptation recovers some of
that loss. Everything is building-level classification using the bounding boxes xBD already
provides — we do **not** do building detection or segmentation.

**Headline result, in five parts:**

1. **No adaptation method helped.** Of the 14 method cells in the main tables (CORAL, DANN, CDAN
   on two backbones, with and without augmentation, plus BatchNorm-only on ResNet), **exactly one
   beats its own source-only baseline by more than the baseline's seed spread** — and it is the
   BatchNorm control, not an alignment loss (+0.019 macro-F1, 4.2 sd). Five cells are reliably
   worse. The rest are inside the noise.
2. **The backbone was worth six times more.** Replacing ImageNet ResNet-34 with DINOv2 ViT-S/14
   (last two blocks fine-tuned) gained **+0.116 macro-F1** on the unseen region, 25.7x the
   baseline's seed spread.
3. **Photometric augmentation helped ResNet-34 and did nothing measurable on DINOv2.**
   **+0.083** on caribbean for the ResNet baseline (18.3 sd), **+0.022** for the DINOv2 baseline
   (1.5 sd, noise). It only ever moves the split with the largest appearance shift, and the
   stronger backbone already handles that shift. See 10.12.
4. **We can now say why DA fails, from measurements rather than theory** (10.13). The DANN/CDAN
   discriminator converges to chance while an offline probe still separates the same features at
   0.70-0.75, and the useless domain term eats 60-65 % of the training loss. CORAL's objective
   converges to ~0 yet is only 3 % of the loss and leaves separability untouched. When we gave
   DANN/CDAN a stronger discriminator it *did* align the features much better (probe 0.727 ->
   0.629) and caribbean still did not reliably improve (10.13a) — which is the label-shift bound
   measured rather than inferred.
5. **We beat the paper's method without using any target labels** (10.15). Paper 2's recipe
   (unsharp preprocessing + supervised fine-tuning on labelled target data) scores 0.3073 on
   caribbean. Our best label-free configuration scores 0.3545, **+0.047 and 3.1x the paper
   method's own seed spread**. The unsharp preprocessing on its own is worth +0.005 (noise), so
   the paper method's entire gain is the target labels.

Section 10 has the numbers, section 11 the explanation.

---

## 2. Data decisions

### 2.1 Why only "wind"

The proposal asks for domain adaptation across regions. Holding the hazard type fixed removes
one confound. From the EDA over tier1 + tier3 + test (10,101 image pairs, 370,976 buildings,
19 events), **wind** is the only `disaster_type` with enough buildings in all four damage classes
across several events (at least 449 per class in every wind event).

`disaster_type` comes from the label metadata, not from the event name, and it describes **what
caused the damage**. Read from every event's post-disaster JSON:

| disaster_type | events |
| --- | --- |
| wind | hurricane-matthew, hurricane-michael, joplin-tornado, moore-tornado, tuscaloosa-tornado |
| flooding | hurricane-florence, hurricane-harvey, midwest-flooding, nepal-flooding |
| fire | pinery-bushfire, portugal-wildfire, santa-rosa-wildfire, socal-fire, woolsey-fire |
| tsunami | palu-tsunami, sunda-tsunami |
| volcano | guatemala-volcano, lower-puna-volcano |
| earthquake | mexico-earthquake |

**xBD has four hurricane-named events but only two are wind events.** Harvey (Houston 2017) and
Florence (Carolinas 2018) did their damage by flooding, so xBD files them under `flooding` and
our subset excludes them. Their class profile agrees: both are dominated by major-damage, the
signature of flood damage, while Michael and Matthew carry far more minor-damage.

So in the report write **"wind-damage hurricanes"**, not "hurricanes". An unqualified "we used
hurricane events" misdescribes what the model saw.

Five wind events: `joplin-tornado`, `moore-tornado`, `tuscaloosa-tornado`, `hurricane-michael`,
`hurricane-matthew`.

### 2.2 Locations are our own labels

The script derives a location from the event name, which gives the _storm_ name for hurricanes
(`michael`), not a place. We override it in `configs/event_location.json`:

| Event                                 | Location     | Hazard    |
| ------------------------------------- | ------------ | --------- |
| joplin-tornado, moore-tornado         | `us-central` | tornado   |
| tuscaloosa-tornado, hurricane-michael | `us-south`   | mixed     |
| hurricane-matthew                     | `caribbean`  | hurricane |

### 2.3 Domain roles

| Role          | Location   | Buildings | Labels used in training |
| ------------- | ---------- | --------- | ----------------------- |
| Source        | us-central | 37,068    | yes                     |
| Target        | us-south   | 49,226    | **no**                  |
| Held-out test | caribbean  | 22,630    | no                      |

### 2.4 Should we use tornado only? — answered with data

The hazard sub-type changes along with the region, so this was a fair question. Section 10.2
answers it: **a tornado-only project would have had no domain shift to study.**

Holding the hazard fixed, moving from us-central (Joplin, Moore) to us-south (Tuscaloosa) costs
**+0.0012 macro-F1**. The baseline scores the same on a region it has never seen as on its own
validation split. With no gap, there is nothing for domain adaptation to recover and the
experiment would have had no content.

Switching to tornado-only would also have dropped caribbean entirely, since `hurricane-matthew`
is the only non-US wind event. We would have lost the severe label shift (TVD 0.567) that
explains why alignment fails, and one of three domains.

Mixing hazards is also what deployment looks like: a model trained on past events is applied to
a new event that differs in place, hazard, season and sensor at once. A "pure geographic shift"
is an artificial construct.

The right move was to **measure** the confound rather than remove it.
`scripts/per_event.py` does that using predictions that already exist. See 10.2.

### 2.5 The xBD folders

`tier1`, `tier3`, `test`, `hold`. A research paper using xBD describes tier1 + tier3 as the
training set, `hold` as validation and `test` as test — this is **not** official xView2
documentation, so do not cite it as such. We merge all splits and re-split by location, keeping
the original folder in the `orig_split` column.

---

## 3. What we measured in the data

All numbers below come from our own data, not from papers.

### 3.1 Class distribution per domain (un-classified excluded)

| Domain              | Total  | no-damage | minor  | major  | destroyed |
| ------------------- | ------ | --------- | ------ | ------ | --------- |
| us-central (source) | 37,068 | 74.7 %    | 8.3 %  | 3.9 %  | 13.1 %    |
| us-south (target)   | 49,226 | 67.4 %    | 21.0 % | 6.9 %  | 4.7 %     |
| caribbean (test)    | 22,630 | 17.9 %    | 54.5 % | 12.0 % | 15.6 %    |

Total variation distance between these distributions:

| Pair            | TVD       |
| --------------- | --------- |
| source ↔ target | 0.156     |
| source ↔ test   | **0.567** |
| target ↔ test   | 0.495     |

**This prediction held.** We wrote before any training that CORAL and DANN align the _marginal_
feature distribution and implicitly assume similar class proportions, so at TVD 0.567 we should
expect adaptation to fail on caribbean. It did, on two backbones. Section 11 explains why this
is a theorem, not bad luck.

Every class has at least 1,454 buildings in every domain, so per-class F1 is measurable
everywhere.

### 3.2 Building size

Median bounding-box side, in pixels, with `gsd` from the image metadata:

| Event              | Role   | Median side | gsd  | Median ground size |
| ------------------ | ------ | ----------- | ---- | ------------------ |
| hurricane-matthew  | test   | 23.0 px     | 2.03 | 46.7               |
| joplin-tornado     | source | 35.1 px     | 2.35 | 82.6               |
| moore-tornado      | source | 39.2 px     | 1.73 | 67.8               |
| tuscaloosa-tornado | target | 37.8 px     | 1.86 | 70.2               |
| hurricane-michael  | target | 41.0 px     | 2.07 | 84.9               |

Caribbean buildings are genuinely smaller (about 47 against 68–85 in ground units), not just
imaged at coarser resolution. Source and target are well matched on this axis.

`hurricane-matthew` is also the only event with a **varying** gsd (1.59 to 2.77).

### 3.3 Black (no-data) pixels

Only **69 of 108,916 crops (0.06 %)** are more than half black. The Dataset filters at
`max_black=0.5`, which removes those 69 and changes nothing else.

### 3.4 Pre/post sharpness

Mean squared image gradient, post divided by pre:

| Event              | Domain | post / pre |
| ------------------ | ------ | ---------- |
| hurricane-matthew  | test   | 0.7        |
| joplin-tornado     | source | 0.8        |
| moore-tornado      | source | 0.8        |
| tuscaloosa-tornado | target | 1.0        |
| hurricane-michael  | target | 1.1        |

Checked because the caribbean post crops looked blurrier by eye. The source events show the same
pattern (0.8), so there is no "blurry means test domain" shortcut for the model to learn.

Worth noting: by this measure the **target** (1.0–1.1) is further from the source (0.8) than the
test is (0.7), while class distribution and building size both say caribbean is the outlier. The
shift is multi-dimensional, and a single global alignment cannot address all axes at once.

---

## 4. Preprocessing decisions

### 4.1 Crops

```
side = max(bbox_width, bbox_height)
box  = clip(1.5 * side, 16, 256)       square, centred on the building
                                       clamped to the image, zero-padded at edges
resize to 64 x 64, same box for pre and post
```

- **1.5x margin**: context matters for damage (debris, missing roof), and it keeps the target
  building filling about two thirds of the crop.
- **64 x 64**: typical box is 35–62 px, so this is close to native. The limit is the satellite
  resolution, not the output size.
- **Scale-normalised, not a fixed window**: caribbean buildings are half the linear size of the
  others. A fixed window would let the model use size as a shortcut that breaks on the test
  domain.
- **Floor 16 px, cap 256 px.**

DINOv2 needs an input that is a multiple of 14, so the **encoder** resizes 64 → 126 on the fly
(`model.input_size`). The crops folder is unchanged, so both backbones read identical data.

### 4.2 Filters

- `un-classified` dropped (3,857 buildings).
- `side < 5` dropped (8 buildings).
- We first tried `side < 8`, which drops 1.02 % overall but **18.4 % of the dropped crops were
  destroyed** — a 2x over-representation. Lowering the threshold to 5 removes that bias.

After filtering: **108,916 crops** from 112,781 buildings.

### 4.3 Augmentation

Two backends, chosen by `data.aug.backend`. Both apply the **same random parameters** to the pre
and post crop, and both run only on `source_train` / `target_train`, never on evaluation splits.

**`torchvision` (default, what every run before 2026-11-27 used).** Geometric only: horizontal
flip, 90° rotations, ±10° rotation, 0.9–1.1 scale.

**`albumentations` (new).** The same geometry plus photometric transforms:

| transform | setting | resolved range | p |
|---|---|---|---|
| RandomBrightnessContrast | `0.3` | brightness ±0.3, contrast ±0.3 | 0.5 |
| HueSaturationValue | `[10,20,10]` | hue ±10, sat ±20, value ±10 (OpenCV HSV units) | 0.5 |
| RandomGamma | `[80,120]` | gamma 0.8–1.2 | 0.5 |
| GaussianBlur | `[0,1.0]` | sigma 0–1.0 px | 0.5 |
| GaussNoise | `[0,0.05]` | std 0–5 % of the 0–1 range (≈0–13/255) | 0.5 |
| CoarseDropout | `0.2` | 1–3 holes, each 5–20 % of width and height | 0.2 |

All photometric knobs default to **off**, so an old config reproduces exactly. The schema rejects
a photometric value unless `backend=albumentations`, so a silently ignored setting is impossible.

**The pre/post pair gets one shared draw**, via albumentations' `images` target. Verified: feed
two identical crops in and they come out identical, 200/200 draws, for every transform
*including* `GaussNoise` and `CoarseDropout` — so the exact pixel noise realisation is shared,
not just its magnitude. That matters here: the model computes `f_post − f_pre`, and independent
noise would inject a fake difference signal into exactly the feature that carries the label.

Cost: 1088 µs/sample against 281 for torchvision, about 6 s of CPU per epoch at 2 workers,
overlapped with GPU compute. Not worth changing `data.workers` for.

**Correction to an earlier version of this file.** It said *"No photometric augmentation, because
changing colours would interfere with exactly what CORAL and DANN are trying to align."* We
tested that, and the reasoning did not hold up. On ResNet-34 augmentation helped the baseline
most (+0.083 on caribbean) but it helped every method by a similar amount (+0.051 to +0.068), so
the "it gives alignment less to work with" story is not what the numbers show — the ranking of
methods is unchanged, the whole set just moves up. Avoiding it would have cost the largest single
input-side gain in the project for no benefit (10.12).

Implementation detail for the torchvision path: the random numbers come from Python's `random`,
not numpy. PyTorch's DataLoader reseeds `random` in each worker but **not** numpy's global
generator. `vflip` was added to the config for the albumentations backend and originally not
wired into `augment_pair()`, so it was silently ignored on the torchvision path — fixed.

---

## 5. Splits

### 5.1 Stratified group split

Three constraints at once: a whole image goes to one split; each event contributes the same
fraction; the damage-class mix is similar on both sides. Plain random image selection fails the
third, because in a tornado track one image can be almost entirely destroyed and the next
untouched. Our first split (random, seed 42) gave `source_val` 20.1 % destroyed against 11.4 %
in `source_train`.

We use `StratifiedGroupKFold` with `groups=image_id` and `y=label_id`, run inside each event.
On synthetic data with the same skew, across 8 seeds:

|            | mean TVD | worst | best  |
| ---------- | -------- | ----- | ----- |
| random     | 0.124    | 0.269 | 0.027 |
| stratified | 0.040    | 0.057 | 0.022 |

### 5.2 The chosen seed

Stratified seeds still vary (0.012 to 0.108), so we scanned 10 and chose **seed 8**:
source TVD 0.012, target TVD 0.021. The split was chosen for balance **before any model was
trained**, using no test information. Choosing a split after seeing test scores would not be
legitimate.

### 5.3 The five splits

Counts after the Dataset drops the 69 mostly-black crops:

| Split          | Buildings | Used for                                       |
| -------------- | --------- | ---------------------------------------------- |
| `source_train` | 31,339    | training, with labels                          |
| `source_val`   | 5,699     | selecting the best epoch                       |
| `target_train` | 41,272    | unlabelled target batches                      |
| `target_test`  | 7,920     | **main result**                                |
| `test`         | 22,617    | unseen domain, hardest case                    |

**The split is fixed for every run.** `run.seed` changes only the model initialisation and the
data order.

---

## 6. Model

### 6.1 Architecture

```
pre  crop ─┐
           ├─ encoder (shared weights) ─> f_pre, f_post
post crop ─┘
f = [f_pre, f_post, f_post − f_pre]
z = Dropout(ReLU(Linear(f, 256)))          the feature CORAL / DANN / CDAN align
logits = Linear(z, 4)
```

Two encoder families, chosen by `model.backbone`:

| Backbone | Pretraining | Params | Input | Feature |
| --- | --- | --- | --- | --- |
| `resnet34` | ImageNet, supervised | 21.7 M total | 64×64 native | 512 |
| `dinov2_vits14` | LVD-142M, self-supervised | 22.1 M | 126×126 (multiple of 14) | 384, or 768 with `cls+avg` |

For DINOv2 we use `vit_pool: cls+avg` — the class token concatenated with the mean patch token,
the usual linear-probe read-out. Taking the class token alone throws away the patch-level detail
that is a ViT's main advantage over a ResNet's 2×2 final feature map.

`model.trainable_blocks` controls freezing: `-1` whole encoder, `0` frozen, `n` last n blocks.
Note it means different things per family — DINOv2 has 12 transformer blocks, so `n=2` trains
16 % of the encoder; ResNet-34 has 5 groups and most of its parameters are late, so `n=2` trains
94 %.

### 6.2 Why these choices

- **Shared weights, two branches.** The xView2 work reports that plain 6-channel stacking and
  image subtraction both performed poorly, while shared-weight branches worked.
- **`f_post − f_pre`** is our addition, not from the papers. Ablatable with
  `--set model.fusion=concat`.
- **Correction worth remembering:** the xView2 competition's best result was _not_ "ResNet34 +
  SE-ResNeXt50". It was an ensemble of 4 architectures x 3 seeds, averaged with equal weights.
- **Bottleneck 256, not 512.** CORAL estimates a `d x d` covariance from a single batch; at
  `d = 512` with batch 64 that estimate has rank 63 out of 512 and is mostly noise. Batch was
  raised to 128 at the same time, so the batch now exceeds the feature dimension.
- **DINOv2 at 126, not 224.** 126 gives 81 patch tokens at about 6× the ResNet cost; 224 gives
  256 tokens at 21×. 126 is what fits on a laptop. **Our DINOv2 numbers are therefore a lower
  bound** — the model is being used outside its native resolution.

### 6.3 What we checked before trusting the DINOv2 claim

The suggestion to use DINOv2 came with several arguments. We checked each:

| Claim | Verdict |
| --- | --- |
| ImageNet CNNs are texture-biased | Holds (Geirhos et al., ICLR 2019) and fits our failure mode |
| ViT-S/14 "matches ResNet34's speed/memory" | **True on parameters, false on compute.** 21× at 224, 6× at 126 |
| DINOv2 patch tokens preserve spatial detail | Holds; the paper shows frozen features beating baselines on dense tasks |
| LVD-142M "includes aerial/overhead views" | **Not supported.** Named sources are ImageNet-22k/1k, Google Landmarks and fine-grained natural-image sets |
| Difference of DINOv2 embeddings is "cleaner" | Untested speculation |

A 2025 systematic study of pretraining for satellite tasks found none of the satellite-specific
pretrained models consistently beat general-purpose baselines at ViT-B scale, so "DINOv2 will
obviously be much better on overhead imagery" was not safe to assume. We measured it instead.

---

## 7. Algorithms

All methods use the identical network. Only the loss changes, so a difference between methods
cannot come from the architecture.

| Config     | Sees target images | Target loss      | Role                    |
| ---------- | ------------------ | ---------------- | ----------------------- |
| `baseline` | no                 | —                | the number to beat      |
| `bn_only`  | yes                | **zero**         | control: BatchNorm only |
| `coral`    | yes                | covariance match | unsupervised DA         |
| `dann`     | yes                | adversarial      | unsupervised DA         |
| `cdan`     | yes                | conditional adv. | unsupervised DA         |

`oracle` (source + **labelled** target) was dropped. Its seed-3 run scored 0.5085 on
`target_test`, below the baseline's 0.5324, which we never explained.

### 7.1 CORAL

Deep CORAL (arXiv 1607.01719):

```
L_coral = || C_s - C_t ||_F^2 / (4 d^2)
L = L_cls + lambda * L_coral
```

No new parameters. Covariances are over the batch, so `drop_last=True` matters. `lambda_weight`
is 40 with a 5-epoch ramp. **The loss scale depends on `d`, so `lambda_weight` has to be
rechecked whenever `model.bottleneck` changes** — this is an open item for the DINOv2 CORAL run.

### 7.2 DANN

Ganin et al. (arXiv 1505.07818):

```
L = L_cls - lambda * L_domain            (the gradient reversal layer implements the minus)
lambda_p = 2 / (1 + exp(-gamma * p)) - 1,   gamma = 10, p = progress 0 -> 1
```

With gamma = 10 the ramp is 85 % complete by p = 0.25; **lower** gamma stretches it out (we got
this backwards once).

### 7.3 CDAN

Long et al. (arXiv 1705.10667). The discriminator sees the outer product of the feature and the
predicted class distribution:

```
T(z, g) = g (x) z        flattened to (C * d) = 4 * 256 = 1024
```

so the encoder is pushed to align p(z|y) rather than p(z). The softmax is **detached** before
the outer product — the conditioning tells the discriminator which class it is looking at, and
must not train the classifier.

`entropy: true` gives CDAN+E, which weights examples by prediction confidence. We left it off:
our model is confidently *wrong* on caribbean, so +E would upweight exactly those examples.

Verified against hand calculations: the multilinear map matches an explicit outer product
exactly; entropy weight is 1.25 for a uniform prediction and 2.00 for a one-hot one; the
gradient reversal flips the encoder gradient exactly (cosine −1.0000) and leaves the
discriminator gradient untouched; the detach produces no classifier gradient.

### 7.4 bn_only — the control

CORAL and DANN forward an unlabelled target batch every training step while the model is in
train mode. Every BatchNorm layer therefore updates its running mean and variance with target
statistics. The baseline never does. That is free adaptation — essentially AdaBN — and it has
nothing to do with the alignment loss.

`bn_only` forwards the same target batches and returns a loss of exactly zero:

```
baseline -> bn_only      what BatchNorm adaptation is worth on its own
bn_only  -> coral/dann   what the alignment loss actually adds
```

**No equivalent control is needed on DINOv2, and `bn_only` is not a valid run there.** A ViT uses
LayerNorm, which keeps no running statistics, so nothing adapts for free. On DINOv2 `bn_only` is
therefore a **no-op**: it forwards target batches under `no_grad` and returns loss 0, which on a
LayerNorm network leaves the model mathematically identical to the baseline. The only thing that
differs is the random-number stream, so a `bn_only` DINOv2 run is a baseline run with a different
seed wearing a different name. We ran one before noticing this (`bn_only_dinov2_ft2_aug`,
caribbean 0.3778, single seed) and it is **excluded from every table in this file** — quoting it
as a method result would be reporting seed noise. It does make a decent accidental check that the
DINOv2 seed spread we report (sd 0.0151) is real: 0.3778 against 0.3545 +/- 0.0153 is about
1.5 sd, which is what one more draw of the same model looks like.

That LayerNorm property is also why the DINOv2 DA comparison is the cleaner of the two: there is
no BatchNorm effect riding along, so any difference from the baseline has to come from the
alignment loss.

### 7.5 Separate forward passes — correction

**An earlier version of this file was wrong here.** It said two separate forward passes stop
BatchNorm from mixing the domains. That is only half true. Separate passes stop the two domains
being mixed inside one batch statistic. They do **not** stop BatchNorm's _running_ statistics
from being updated by target data:

```
train mode, no_grad : running_mean moved by 0.001108
eval  mode, no_grad : running_mean moved by 0.000000
```

Confirmed by comparing a baseline and a bn_only checkpoint trained with the same seed:

```
BatchNorm running stats : max abs diff 0.817259  (72 tensors)
learned weights         : max abs diff 0.004512
```

### 7.6 Terminology

"Transfer learning" is ambiguous here, because _every_ run uses pretrained weights. Name the
runs by **which labels and which images they see**. Paper 1's method is supervised fine-tuning
on labelled target data, so its numbers are not comparable to our unsupervised results.

---

## 8. Training settings

| Setting       | Value                                                 | Source                                 |
| ------------- | ----------------------------------------------------- | -------------------------------------- |
| loss          | weighted cross-entropy                                |                                        |
| class weights | `w_c = N / (C * n_c)`, from the source training split | paper 2 uses `1/f_c`                   |
| optimiser     | AdamW                                                 | paper 2                                |
| lr            | 2e-4 (new layers), 2e-5 (encoder)                     | paper 2's 2e-4                         |
| weight decay  | 1e-6                                                  | paper 2                                |
| scheduler     | cosine over `optim.epochs`                            |                                        |
| batch         | 128 source + 128 target                               | raised from 64 for CORAL's covariance  |
| bottleneck    | 256                                                   | see 6.2                                |
| epochs        | 25                                                    | see 10.6                               |
| AMP           | CUDA only                                             | not reliable on MPS                    |

Class weights on the chosen split: `[0.334, 3.056, 6.438, 1.910]`, a 19:1 ratio.

We chose class weights over a `WeightedRandomSampler` for one reason specific to this project: a
sampler would make the source batch class-balanced while the target batch cannot be (no labels),
so CORAL and DANN would partly be aligning away an artefact we created ourselves.

### 8.1 Model selection

Best epoch is chosen on `source_val` macro-F1. **Never on target labels** — that is the mistake
to avoid, and paper 1 is loose about it.

### 8.2 Early stopping

Implemented (`optim.early_stop`, `optim.min_epochs`) but **off**, and it stayed off. Section 10.7
shows why: validation loss turns upward 10–18 epochs before macro-F1 peaks, so patience on the
loss would stop every run far too early.

Patience on **macro-F1** would be safe, since that is the selection metric, but the best epoch
varies a lot between configurations — 6 for resnet DANN, 22 for the augmented resnet baseline —
so any patience short enough to save real time risks cutting a run that is still improving.
Patience 8 with `min_epochs 12` is the setting to use if a future run needs it. Note that every
run so far did a full 25 epochs; if a later one stops early, say so, because a reader comparing
epoch counts will otherwise wonder.

---

## 9. Metrics

- **macro-F1** is the headline. 74 % of source buildings are no-damage, so accuracy would reward
  a model that ignores the damaged classes.
- Also reported: per-class F1, recall, precision, balanced accuracy, confusion matrix.
- 3 seeds per configuration (1, 3, 14), **mean ± std**. The baseline's own spread is the bar for
  what counts as a difference, and it is quoted in sd units throughout section 10.
- **Chance level on caribbean is macro-F1 ≈ 0.226** for uniform random guessing and 0.176 for
  always predicting minor-damage, given that split's class shares (`scripts/chance_level.py`).
  Our ResNet baseline at 0.2168 is *at* chance on the unseen region. Say this in the report — it
  reframes the whole result from "the baseline is weak" to "the baseline has transferred nothing",
  and it is why the gains from the backbone and from augmentation matter as much as they do.

---

## 10. Results

Reproduce with `python scripts/summarize.py`.

### 10.1 Backbones — macro-F1, mean ± std over 3 seeds

| Configuration | source_val | target_test | test (caribbean) |
|---|---|---|---|
| ResNet-34, fine-tuned | 0.7116 ± 0.0039 | 0.5335 ± 0.0035 | 0.2168 ± 0.0045 |
| ResNet-34, frozen | 0.6103 ± 0.0037 | 0.4419 ± 0.0037 | 0.2113 ± 0.0013 |
| DINOv2 ViT-S/14, frozen | 0.7124 ± 0.0074 | 0.5133 ± 0.0026 | **0.3422** ± 0.0106 |
| **DINOv2 ViT-S/14, last 2 blocks** | **0.7553** ± 0.0046 | **0.5572** ± 0.0051 | 0.3323 ± 0.0151 |

All four rows are 3 seeds.

DINOv2 with the last two blocks fine-tuned beats the ResNet baseline on **every** split:

| split | gain | in units of the ResNet baseline's sd |
|---|---|---|
| source_val | +0.0437 | 11.2× |
| target_test | +0.0237 | 6.8× |
| test | +0.1155 | 25.7× |

**Why the frozen-ResNet row matters.** The first DINOv2 run was frozen, so it changed two things
at once — backbone and freezing. Freezing a ResNet makes everything worse (−0.1013, −0.0916,
−0.0055), which rules out "freezing is what helped". Frozen against frozen, DINOv2 beats ResNet
by **+0.102, +0.071 and +0.131** on the three splits. That is the controlled comparison, and it
is now 3 seeds on both sides.

**The frozen-vs-ft2 trade.** Unfreezing two blocks buys +0.043 on source_val and +0.044 on
target_test, and costs −0.010 on caribbean. Adaptation to the source helps nearby domains and
slightly hurts the far one — the same pattern the frozen-ResNet control showed, just milder.

### 10.2 Where the shift actually comes from

`scripts/per_event.py` scores `target_test` separately for its two events. Together with
`source_val` and the caribbean `test` split that gives a near-factorial design. Every cell
except `source_val` is out-of-domain for the baseline, which never sees target images, so the
baseline column is the clean one. **All per-event numbers below are 3 seeds.**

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

Three things follow.

**1. Geographic shift between US states is nil.** Missouri/Oklahoma → Alabama costs +0.001. The
−0.178 aggregate gap we report on `target_test` is entirely `hurricane-michael`.

**2. Both hazard and large-scale geography matter, by similar amounts.** Changing hazard inside
the US costs −0.267. Changing country at fixed hazard costs −0.229. An earlier draft of this
file said "geography costs nothing" — that was wrong, and came from testing only a small
geographic change.

**3. The backbone fixed geography, not hazard.**

| effect | DINOv2 − ResNet |
|---|---|
| geography, small | +0.0143 |
| **geography, large** | **+0.1150** |
| hazard | **−0.0575** |

DINOv2's entire +0.116 on caribbean is geographic robustness. On the hazard axis it is slightly
*worse* than ResNet. This also resolves what looked like an anomaly in the aggregate numbers:
DINOv2 gained +0.116 on matthew but +0.0005 on michael, both hurricanes. They differ on the
geographic axis, which is the one DINOv2 helps with.

**Nothing improved the hurricane event.** Across every 3-seed configuration on both backbones,
the best score on `michael` is 0.4462 against the baseline's 0.4457. The baseline's own spread on
this event is 0.0031 (ResNet) and 0.0093 (DINOv2).

| config | michael | vs its own baseline |
|---|---|---|
| baseline (ResNet) | 0.4457 ± 0.0031 | — |
| bn_only | 0.4435 ± 0.0030 | −0.0022 |
| coral | 0.4436 ± 0.0024 | −0.0021 |
| dann | 0.4435 ± 0.0030 | −0.0022 |
| cdan | 0.4228 ± 0.0057 | **−0.0229** |
| baseline + aug | 0.4329 ± 0.0023 | **−0.0128** |
| DINOv2 ft2 | **0.4462** ± 0.0093 | +0.0005 |
| DINOv2 ft2 + aug | 0.4273 ± 0.0084 | −0.0189 |
| coral on DINOv2 | 0.4320 ± 0.0036 | −0.0142 |
| dann on DINOv2 | 0.4420 ± 0.0037 | −0.0042 |
| cdan on DINOv2 | 0.3973 ± 0.0031 | **−0.0489** |

**One single-seed exception.** `coral_r34_lam200` reaches 0.4559 on michael, +0.0102 over the
baseline and 3.3x its spread. It is one seed, it is a lambda setting we rejected for other
reasons, and the same run is *worse* than default CORAL on caribbean (0.2188 vs 0.2235). Treat it
as unreplicated and say so rather than leaving it out — it is the only number in the project that
contradicts "nothing improved the hurricane event", and a reader with the CSV will find it.

**Everything that helped made the hazard gap wider.** The tornado−hurricane difference within
`target_test`, per configuration:

| configuration | tornado | hurricane | gap | vs the baseline's gap |
|---|---|---|---|---|
| baseline_frozen_r34 *(worst model)* | 0.6005 | 0.3531 | +0.2474 | −0.0198 |
| baseline | 0.7128 | 0.4457 | +0.2672 | — |
| baseline + aug | 0.7347 | 0.4329 | +0.3018 | **+0.0346** |
| DINOv2 ft2 | 0.7708 | 0.4462 | +0.3246 | **+0.0574** |
| DINOv2 ft2 + aug *(best model)* | 0.7693 | 0.4273 | +0.3420 | **+0.0748** |

The ordering is monotone in how good the configuration is. Every improvement we found lands on
the tornado event and none of it reaches the hurricane event, so the better the model, the more
lopsided it is. The worst model in the project has the narrowest hazard gap. **This is the
strongest form of "nothing fixed the hazard axis"**: it is not that our fixes failed to help
there, it is that they actively widened the gap, which means they are all solving the same part
of the problem.

**Augmentation has opposite signs on the two events.** `baseline_aug` gains +0.0219 on tuscaloosa
(3.6 sd) and loses −0.0128 on michael (4.1 sd); on DINOv2 it is flat on tuscaloosa (−0.0015) and
loses −0.0189 on michael (2.0 sd). That is the whole explanation for the aggregate `target_test`
numbers in 10.12 looking like noise on ResNet and reliably negative on DINOv2 — the two events
cancel on one backbone and do not on the other. Report the per-event split for augmentation too,
not just for DA.

**Limits of this design.** `hurricane-matthew` is the only non-US wind event in xBD, so the
−0.229 geographic effect rests on a single event and cannot be replicated inside this dataset.
"Geography, large" also bundles country, building materials, building size (23 px against
41 px), varying GSD and a very different label distribution — realistic regional transfer, not a
pure coordinate change. Two cells of the design do not exist in xBD's wind data: us-central
hurricane and caribbean tornado.

### 10.3 Domain adaptation on ResNet-34 — mean ± std over 3 seeds

| Method | source_val | target_test | test |
|---|---|---|---|
| baseline | 0.7116 ± 0.0039 | 0.5335 ± 0.0035 | 0.2168 ± 0.0045 |
| **bn_only** | **0.7207** ± 0.0028 | **0.5350** ± 0.0024 | **0.2356** ± 0.0080 |
| coral | 0.7166 ± 0.0030 | 0.5317 ± 0.0030 | 0.2235 ± 0.0105 |
| dann | 0.7130 ± 0.0028 | 0.5320 ± 0.0042 | 0.2274 ± 0.0084 |
| cdan | 0.6910 ± 0.0068 | 0.5067 ± 0.0041 | 0.2083 ± 0.0052 |

Decomposition, against the baseline's own seed-to-seed spread:

| Split | baseline sd | BatchNorm | CORAL loss | DANN loss | CDAN loss |
|---|---|---|---|---|---|
| source_val | 0.0039 | **+0.0091** above noise | −0.0041 worse | −0.0077 worse | **−0.0297** worse |
| target_test | 0.0035 | +0.0015 within noise | −0.0033 within noise | −0.0030 within noise | **−0.0283** worse |
| test | 0.0045 | **+0.0188** above noise | −0.0121 worse | −0.0082 worse | **−0.0273** worse |

The BatchNorm and CORAL/DANN columns are measured from `bn_only`, which is the right comparison:
`bn_only` is what CORAL and DANN get for free before their loss does anything.

On `source_val` and `test` the `bn_only` separation is complete, not just a difference of means —
every `bn_only` seed beats every `baseline` seed.

CDAN is below the plain baseline on all three splits, and on `test` the gap (−0.0085) is 1.9x the
baseline's sd. It is the worst method on this backbone, which matches what it does on DINOv2
(10.4).

Without the `bn_only` control we would have concluded "CORAL ≈ baseline, no effect". The real
story is that the methods did transfer something, it was BatchNorm riding along for free, and
their actual objectives subtracted from it.

**Retired result.** An earlier seed-3-only run showed CORAL at +0.008 on `target_test`. With
three seeds that is inside the noise. Single-seed differences on this dataset mean nothing — see
10.4 for two more cases where a single seed pointed the wrong way.

### 10.4 Domain adaptation on DINOv2 — mean ± std over 3 seeds

σ is the DINOv2 ft2 baseline's own seed spread on that split (0.0046 / 0.0051 / 0.0151).

| Method | source_val | target_test | test |
|---|---|---|---|
| baseline | 0.7553 ± 0.0046 | **0.5572** ± 0.0051 | **0.3323** ± 0.0151 |
| CORAL | **0.7590** ± 0.0040 (+0.8σ) | 0.5361 ± 0.0138 (**−4.1σ**) | 0.3236 ± 0.0163 (−0.6σ) |
| DANN | 0.7471 ± 0.0012 (−1.8σ) | 0.5471 ± 0.0059 (**−2.0σ**) | 0.2933 ± 0.0052 (**−2.6σ**) |
| CDAN | 0.7476 ± 0.0023 (−1.7σ) | 0.4980 ± 0.0050 (**−11.6σ**) | 0.3130 ± 0.0086 (−1.3σ) |

No method beat the baseline on either domain-shifted split. CORAL edges past it on `source_val`,
which is the split that does not matter. **CDAN, the method specifically designed for differing
class conditionals, is again the worst on `target_test`** — and on that split it is far outside
any reasonable noise band.

This replicates the ResNet result on a completely different backbone with no BatchNorm
confound, which makes the finding far stronger than a single-backbone result.

**Two single-seed results that seeding killed.** This table used to be seed 3 only, and in that
version two cells looked like wins:

| cell | at seed 3 | at 3 seeds | verdict |
|---|---|---|---|
| CORAL, caribbean | 0.3370, above the baseline's 0.3291 | 0.3236 ± 0.0163 vs 0.3323 ± 0.0151 | below |
| CDAN at λ×5, caribbean | 0.3498, the best DA number we had | default CDAN 0.3130 ± 0.0086 | below |

Both disappeared. Keep this in the report as a worked example of why single seeds were not good
enough here, rather than deleting it — it is the cheapest possible demonstration of note 5 in
section 15.

**The flat aggregate hides two opposite effects.** Split by event (10.2), the DA methods land
*above* the baseline on the event that barely differs from the source and *below* it on the one
that does. 3 seeds, sd multiples against the DINOv2 baseline's own per-event spread (tuscaloosa
0.0047, michael 0.0093):

| method | tuscaloosa (small shift) | michael (large shift) |
|---|---|---|
| CORAL | +0.0023 (0.5 sd) | −0.0142 (1.5 sd) |
| DANN | +0.0089 (1.9 sd) | −0.0042 (0.5 sd) |
| CDAN | +0.0031 (0.7 sd) | **−0.0489 (5.3 sd)** |

**The direction is consistent — all three up on tuscaloosa, all three down on michael — but only
CDAN's michael loss clears the noise band.** Say it that way. Six cells agreeing in sign is worth
reporting (the chance of that under no effect is 1 in 32), and it is the Zhao tradeoff visible
inside a single split: alignment pays where there is little to align and costs where there is a
lot. But do not quote the individual tuscaloosa gains as results; they are fractions of a seed
spread.

It is also why the aggregate `target_test` numbers look like flat noise — two opposite effects
averaging out.

The same pattern shows on ResNet, where the clearest case is not an alignment loss at all:
`bn_only` gains +0.0171 on tuscaloosa (2.8 sd) and loses −0.0022 on michael. CORAL and DANN are
flat on both. CDAN is the exception that is simply bad everywhere, −0.0261 on tuscaloosa and
−0.0229 on michael.

*(An earlier version of this table was seed 3 only and read CORAL at +0.0086 / −0.0129 and CDAN
at +0.0089 / −0.0455. The 3-seed values are close and the story is unchanged, which is worth
knowing: the per-event split was the one seed-3 result in this file that survived seeding
intact.)*

### 10.5 Why CDAN failed — a partial explanation

Our first hypothesis was that CDAN forces the target's predicted label distribution toward the
source's, since aligning the joint p(g, z) implies aligning the marginal p(g). We checked it on
`target_test`:

| | no-dmg | minor | major | destr |
|---|---|---|---|---|
| source prior | 74.7 % | 8.3 % | 3.9 % | 13.1 % |
| **actual target** | 68.8 % | 19.3 % | 6.9 % | 5.1 % |
| baseline predicts | 56.7 % | 31.4 % | 6.3 % | 5.6 % |
| CDAN predicts | 58.2 % | 19.3 % | 8.3 % | 14.2 % |

**Supported:** CDAN did pull the predicted prior toward the source. Distance to the source prior
fell from 25.5 % to 16.5 %. The clearest case is `destroyed`, which went 5.6 % → 14.2 % when the
truth is 5.1 % and the source is 13.1 % — it nearly tripled its destroyed predictions and landed
almost exactly on the source prior.

**Not supported:** CDAN also got *closer to the truth overall* — distance to the actual target
distribution improved from 12.6 % to 10.5 %, and `minor-damage` went from a badly over-predicted
31.4 % to exactly the correct 19.3 %.

So the hypothesis holds for one class and fails as a global story. CDAN has a better predicted
marginal and a macro-F1 that is 0.049 lower, which means its per-example decisions got worse
even as its overall class balance improved.

**Closed.** Per-class F1 is now available for every group (10.8). The prediction was that
`destroyed` F1 collapses, because at 14.2 % predicted against 5.1 % actual precision cannot
exceed about 0.36. That is roughly what happens, and it is the main reason CDAN's macro-F1 is
below the baseline on `target_test` even with a better-looking predicted marginal. The lesson for
the report: matching the predicted class *shares* to the truth is not the same as getting
individual buildings right, and macro-F1 scores the second thing.

### 10.6 Domain gap

| Configuration | source → target | source → test |
|---|---|---|
| ResNet-34 baseline | −0.1781 (−25.0 %) | −0.4948 (−69.5 %) |
| ResNet-34 baseline + aug | −0.1803 (−25.1 %) | −0.4191 (−58.3 %) |
| ResNet-34 bn_only | −0.1857 (−25.8 %) | −0.4852 (−67.3 %) |
| ResNet-34 frozen | −0.1683 (−27.6 %) | −0.3990 (−65.4 %) |
| DINOv2 frozen | −0.1991 (−27.9 %) | −0.3703 (−52.0 %) |
| DINOv2 ft2 | −0.1981 (−26.2 %) | −0.4230 (−56.0 %) |
| DINOv2 ft2 + aug | −0.2031 (−27.1 %) | **−0.3953** (−52.7 %) |
| src_unsharp (paper 2, stage 1) | −0.1836 (−25.8 %) | −0.4888 (−68.8 %) |
| finetune_unsharp (paper 2, stage 2) | **−0.1589** (−24.0 %) | −0.3553 (**−53.6 %**) |

DINOv2 narrowed the caribbean gap from 69 % to 52–56 %, and augmentation narrowed it further on
both backbones. No *alignment method* narrowed anything. Note the relative gap to us-south did
not improve — DINOv2 raised both ends roughly equally there.

`finetune_unsharp` has the smallest relative gap of any run (−24.0 % and −53.6 %), but it buys
that by being worse at the source: its `source_val` is 0.6625, the lowest of any fine-tuned run.
A small *relative* gap is easy to get by being bad everywhere, so read this column next to the
absolute scores in 10.15, never on its own.

**These aggregates hide the event split.** Section 10.2 decomposes the same gap into a zero
geographic effect within the US and a large hazard effect. Quote 10.2 in the report, not this
table.

### 10.7 Epoch budget, and why validation loss is a bad stopping signal

Across every fine-tuned run, validation loss bottoms out 10–18 epochs **before** macro-F1 peaks:

| group | valloss_min_ep | best_f1_ep |
|---|---|---|
| baseline (ResNet) | 7, 7, 8 | 7, 20, 22 |
| bn_only | 5, 7, 7 | 16, 17, 24 |
| coral | 7, 7, 8 | 16, 20, 22 |
| dann | 1, 2, 7 | 16, 18, 18 |
| dinov2 ft2 | 4, 6, 8 | 15, 24, 25 |
| dinov2 frozen | 15, 18, 19 | 13, 20, 20 |

The mechanism is over-confidence: cross-entropy punishes confident mistakes, so the loss worsens
while the ranking of classes still improves. This justifies two choices directly — selecting on
macro-F1 rather than loss, and keeping early stopping off.

DANN has the worst loss divergence (val_rise 0.33–0.39) and was also the weakest method. Frozen
DINOv2 barely diverges at all (0.001–0.009).

**Caveat on ft2:** two of its three seeds peaked at epoch 24 and 25, the budget edge. Its
numbers are a **lower bound**. We did not extend the budget because all 25 runs share it and
that comparability is worth more than a few thousandths.

Reading the plots: compare `cls_loss` against `source_val/loss`, not `loss`.
`loss = cls_loss + adaptation term`, so `loss` is not comparable across methods.

### 10.8 The caribbean failure is a minor-damage failure

Predicted class shares against the truth, on `test` (22,617 buildings):

| Class | Actual | baseline | coral_aug | dann_aug | cdan_aug | bn_only_aug | finetune_unsharp |
|---|---|---|---|---|---|---|---|
| no-damage | 17.9 % | 27.1 % | 18.0 % | 23.0 % | 16.8 % | 20.0 % | 20.6 % |
| minor-damage | **54.5 %** | **5.3 %** | 6.4 % | 8.8 % | 6.1 % | 9.5 % | **19.2 %** |
| major-damage | 12.0 % | 3.6 % | 11.7 % | 14.9 % | 16.2 % | 19.7 % | 11.2 % |
| destroyed | **15.6 %** | **64.0 %** | 63.9 % | 53.3 % | 60.9 % | 50.8 % | 49.0 % |

Every configuration under-predicts minor-damage by at least 3x. `finetune_unsharp` is the closest
at 19.2 %, and it is the only run that has seen any target labels — so the model cannot learn the
target's class balance from unlabelled images alone, which is exactly the label-shift problem in
section 11.

**Per-class F1 on `test`, 3 seeds:**

| Configuration | no-damage | minor | major | destroyed | macro |
|---|---|---|---|---|---|
| baseline | 0.303 | **0.115** | 0.106 | 0.344 | 0.217 |
| bn_only_aug | 0.354 | 0.220 | 0.239 | 0.400 | 0.303 |
| finetune_unsharp *(uses target labels)* | 0.326 | **0.323** | 0.203 | 0.377 | 0.307 |
| baseline_dinov2_ft2_aug | **0.370** | 0.271 | **0.252** | **0.525** | **0.354** |

Minor-damage is the worst class for every configuration, and it is the **majority class** in this
split. The baseline's 0.115 on a class that is 54.5 % of the data is the single biggest hole in
the project. Note that `finetune_unsharp` has the best minor-damage F1 of anything we trained
(0.323) — target labels buy you that one class and little else, which is why its macro-F1 (0.307)
is still below the label-free DINOv2 run (0.354).

Of the 6,326 buildings that **every one of the 33 configurations** gets wrong, **5,315 are
minor-damage** — 84 % of that set, and 43 % of all minor-damage buildings in the split. The
remainder are 775 major-damage, 206 no-damage and 30 destroyed.

*(An earlier version of this file said "10,844 of 15,570, 88 % of all minor-damage". That was
computed over three methods only. With 33 configurations the shared-error set shrinks to 6,326,
and the fraction of all minor-damage that nothing gets right falls to 43 %. The ranking of the
classes is unchanged.)*

The cause is in 3.1: the source is 8.3 % minor-damage, the test domain is 54.5 %, and the class
weights push the model further towards the severe classes.

### 10.9 Error overlap — the gains are churn

One run per configuration (the best seed on `target_test`), all compared against the same
baseline run on the same 22,617 buildings:

| Configuration | correct | accuracy | fixed | broken | net |
|---|---|---|---|---|---|
| baseline | 5,575 | 0.2465 | — | — | — |
| coral | 5,707 | 0.2523 | 1,042 | 910 | **+132** |
| dann | 5,686 | 0.2514 | 1,013 | 902 | **+111** |
| cdan | 5,107 | 0.2258 | 907 | 1,375 | **−468** |
| bn_only | 5,972 | 0.2640 | 1,239 | 842 | +397 |
| baseline_aug | 7,159 | 0.3165 | 2,437 | 853 | +1,584 |
| bn_only_aug | 6,909 | 0.3055 | 2,344 | 1,010 | +1,334 |
| finetune_unsharp | 7,586 | 0.3354 | 3,926 | **1,915** | +2,011 |
| baseline_dinov2_ft2_aug | 7,836 | 0.3465 | 3,705 | 1,444 | +2,261 |
| coral_dinov2_ft2_aug | 8,238 | 0.3642 | 3,954 | 1,291 | **+2,663** |

Every configuration wrong: 6,326 (28.0 %). Every configuration right: 1,104 (4.9 %).

**The alignment methods are churn; the backbone and augmentation are not.** CORAL's net of +132
after fixing 1,042 and breaking 910 is a 1.15:1 ratio — noise. CDAN is actively negative, breaking
more than it fixes. Compare `baseline_aug` at 2.9:1 and `coral_dinov2_ft2_aug` at 3.1:1, which are
real changes to what the model gets right.

`finetune_unsharp` is the interesting one: the highest **broken** count of any configuration
(1,915). Fine-tuning on target labels genuinely rewrites the decision boundary rather than nudging
it, which is why it gains the most on minor-damage and loses the most elsewhere.

Always report fixed and broken, not only the net.

### 10.10 Why macro-F1 is low in absolute terms

| split | `baseline_dinov2_ft2` | `baseline_dinov2_ft2_aug` | best on that split | % of in-domain |
|---|---|---|---|---|
| source_val | 0.755 | 0.750 | 0.759 (`coral_dinov2_ft2`) | — |
| target_test | 0.557 | 0.547 | 0.557 | 74 % |
| test | 0.332 | 0.355 | 0.355 | 47 % |

The in-domain number is the ceiling, and it is only 0.755. Two reasons:

1. **macro-F1 weights all four classes equally**, so `major-damage` (F1 ~0.31 on target) costs as
   much as `no-damage` (~0.79). Those weak classes are 3.9 % and 8.3 % of the training data.
2. **The task is hard at this resolution.** A building is 23–41 pixels at ~2 m GSD, and
   "minor damage" means a few missing shingles. The xBD minor-vs-major boundary is also
   subjective for human annotators.

So the low cross-domain numbers are partly the domain gap and partly the task itself.

**Put the chance level next to these** (section 9). Uniform-random macro-F1 on caribbean is
≈0.226. Our ResNet baseline scores 0.2168 there, so 0.332 and 0.355 are not "a low score on a
hard split" — they are the difference between having transferred nothing and having transferred
something. That is the right way to present the caribbean column in the report.

### 10.11 Domain probe — final checkpoints

How separable two domains are in a run's frozen feature space, measured by training a fresh
classifier to tell them apart, on `source_train : target_train`. These are the **final**
checkpoints; the archived bottleneck-512 numbers this section used to carry are at the end.

**There is a floor.** A probe cannot reach 0.5, because the two domains have different class
mixes, so a probe that knows only the predicted class already separates them. Measured from the
priors in 3.1:

| pair | floor |
|---|---|
| source : target | **0.579** |
| source : caribbean | **0.784** |

Read every number below against 0.579, not against 0.5. That matters: the old framing ("0.73
against a chance level of 0.5") overstated how unaligned the features were.

| run | probe | above the 0.579 floor |
|---|---|---|
| baseline | 0.750 | +0.171 |
| bn_only | 0.729 | +0.150 |
| dann | 0.715 | +0.136 |
| coral | 0.705 | +0.126 |
| baseline_aug | 0.731 | +0.152 |
| cdan_aug | 0.722 | +0.143 |
| coral_aug | 0.710 | +0.131 |
| dann_aug | 0.698 | +0.119 |
| bn_only_aug | 0.695 | +0.116 |
| baseline_dinov2_ft2 | 0.766 | +0.187 |
| coral_dinov2_ft2 | 0.740 | +0.161 |
| dann_dinov2_ft2 | 0.728 | +0.149 |
| cdan_dinov2_ft2 | 0.650 | +0.071 |
| baseline_dinov2_ft2_aug | 0.753 | +0.174 |
| coral_dinov2_ft2_aug | 0.733 | +0.154 |
| dann_dinov2_ft2_aug | 0.727 | +0.148 |
| cdan_dinov2_ft2_aug | 0.717 | +0.138 |
| dann_aug_discC | 0.705 | +0.126 |
| cdan_aug_discC | 0.710 | +0.131 |
| **cdan_dinov2_ft2_aug_discC** | 0.670 | +0.091 |
| **dann_dinov2_ft2_aug_discC** | **0.629** | **+0.050** |

Four things follow.

- **The domains really are far apart**, so attempting alignment was reasonable. The baseline sits
  0.17 above the floor.
- **The alignment losses did move the features, a little.** CORAL takes ResNet from 0.750 to
  0.705, DANN to 0.715 — about a quarter of the way from the baseline to the floor. That is more
  movement than the archived 512 runs suggested, but still far from aligned.
- **The strong-discriminator runs are the best-aligned models in the project.**
  `dann_dinov2_ft2_aug_discC` reaches 0.629, only 0.050 above a floor that cannot be crossed
  without destroying the class information. If alignment were the thing that mattered, that run
  should be the best on caribbean. It is not (10.13a).
- **DINOv2 features are *more* domain-separable than ResNet's** (0.766 vs 0.750) while scoring
  +0.116 better on the unseen region. Separability and transfer are not the same quantity. This
  is the single most awkward fact for the whole domain-alignment premise, and it should be in the
  report.

**Correction worth recording.** We first read DANN's live `dom-acc` (0.54–0.59 during training)
as evidence the domains were already aligned. That was wrong. Live `dom-acc` is not a
separability measure: the encoder is actively fighting that particular discriminator, lambda is
never truly zero, and BatchNorm running statistics are being updated by the target batches. The
frozen-feature probe said 0.750 for the same model. **Use the probe, not `dom-acc`.**

The gap between the two, on the same checkpoints:

| run | live `dom_acc` | offline probe | gap |
|---|---|---|---|
| dann, resnet | 0.541 | 0.715 | +0.174 |
| cdan, resnet | 0.561 | 0.731 | +0.170 |
| dann, dinov2 | 0.565 | 0.728 | +0.163 |
| cdan, dinov2 | 0.573 | 0.650 | +0.077 |

A ~0.17 gap is not a measurement quirk — it is the finding in 10.13. The discriminator being at
chance while an offline probe is not means the discriminator is too weak, not that the features
are aligned.

**Archived, for reference only — the old bottleneck-512 ResNet runs**, measured with an MLP probe
rather than the decision tree used above, so the absolute values are not comparable to the table
above: baseline 0.888 (AUC 0.947) and 0.971 on source:test; coral λ=40 0.851; dann 0.869. Proxy
A-distance baseline 1.552, dann 1.476, coral 1.404, baseline:test 1.884. Per-class probes gave
0.883–0.895 and 0.973–0.982, so the separability was **not** an artefact of the different class
mixes — same-class buildings from the two regions genuinely look different. That was the
strongest evidence in the project for trying a better backbone.

### 10.12 Photometric augmentation

Settings in 4.3. Every cell below is **3 seeds** (1, 3, 14). The sd in brackets is the matching
un-augmented baseline's own spread on that split, so it says how many seed-widths the change is
worth: ResNet 0.0039 / 0.0035 / 0.0045, DINOv2 ft2 0.0046 / 0.0051 / 0.0151.

**Effect of augmentation (augmented − un-augmented), same method, same seeds:**

| method | source_val | target_test | test (caribbean) |
|---|---|---|---|
| ResNet baseline | +0.0068 (1.7 sd) | +0.0046 (1.3 sd) | **+0.0825 (18.3 sd)** |
| ResNet bn_only | −0.0105 (2.7 sd) | −0.0042 (1.2 sd) | **+0.0676 (15.0 sd)** |
| ResNet CORAL | −0.0041 (1.1 sd) | +0.0039 (1.1 sd) | **+0.0507 (11.3 sd)** |
| ResNet DANN | −0.0102 (2.6 sd) | +0.0017 (0.5 sd) | **+0.0638 (14.2 sd)** |
| ResNet CDAN | +0.0001 (0.0 sd) | +0.0139 (4.0 sd) | **+0.0586 (13.0 sd)** |
| DINOv2 baseline | −0.0055 (1.2 sd) | −0.0105 (2.1 sd) | +0.0222 (1.5 sd) |
| DINOv2 CORAL | −0.0090 (2.0 sd) | +0.0001 (0.0 sd) | +0.0313 (2.1 sd) |
| DINOv2 DANN | +0.0064 (1.4 sd) | +0.0068 (1.3 sd) | +0.0122 (0.8 sd) |
| DINOv2 CDAN | −0.0037 (0.8 sd) | +0.0014 (0.3 sd) | +0.0175 (1.2 sd) |

**On ResNet-34 it is the second-largest effect in the project; on DINOv2 it is noise.** Every
ResNet row gains 11–18 seed-widths on caribbean. Every DINOv2 row is at or below 2.1 sd, and the
baseline cell — the one that carries any headline — is 1.5 sd.

*(Correction to an earlier version of this file, which had every augmented run at seed 3 and read
the DINOv2 baseline gain as +0.0430 at 3 sd, i.e. real. With all three seeds the gain is +0.0222
and the spread on both sides is ~0.015, so it is 1.5 sd. The earlier value was one draw, not an
effect.)*

**Why the two backbones differ.** Caribbean is the split with the largest appearance shift
(different country, sensor, GSD, building materials), and photometric augmentation buys robustness
to appearance. DINOv2 already has that robustness — 10.2 shows its whole +0.116 is the
large-scale-geography axis, which is the same axis appearance sits on. So augmentation and the
backbone are **two routes to the same fix**, and applying the second after the first buys almost
nothing. That is consistent with where they end up: ResNet + aug 0.2993, DINOv2 no aug 0.3323,
DINOv2 + aug 0.3545.

It also stays true that **neither touches the hazard axis**, which remains the thing nothing in
this project has improved.

On `source_val` and `target_test` augmentation does essentially nothing on either backbone, with
one exception worth noting: it is reliably **bad** for the DINOv2 baseline on `target_test`
(−0.0105, 2.1 sd). Augmentation trades a little in-domain and near-domain accuracy for far-domain
robustness, which is what it is supposed to do.

**Ranked on caribbean, 3 seeds, each against its own augmented baseline:**

| ResNet-34 | test | vs base | | DINOv2 ft2 | test | vs base |
|---|---|---|---|---|---|---|
| bn_only_aug | **0.3032** ± 0.0019 | +0.0039 | | coral_aug | **0.3549** ± 0.0081 | +0.0004 |
| baseline_aug | 0.2993 ± 0.0115 | — | | baseline_aug | 0.3545 ± 0.0153 | — |
| dann_aug | 0.2912 ± 0.0040 | −0.0081 | | cdan_aug | 0.3305 ± 0.0139 | −0.0240 |
| coral_aug | 0.2742 ± 0.0072 | −0.0251 | | dann_aug | 0.3055 ± 0.0077 | −0.0490 |
| cdan_aug | 0.2669 ± 0.0092 | −0.0324 | | | | |

Same ordering as without augmentation: plain baseline at the top (tied with `bn_only` on ResNet
and with CORAL on DINOv2), every other alignment method below. **Augmentation raised the floor; it
did not change the conclusion about DA.**

**The best caribbean score in the project is 0.355**, and it is a tie between
`coral_dinov2_ft2_aug` (0.3549 ± 0.0081) and `baseline_dinov2_ft2_aug` (0.3545 ± 0.0153) — a
difference of 0.0004, which is a thirtieth of a seed-width. Report it as a tie, and note that the
tie means CORAL contributed nothing: a label-free run with no alignment objective at all reaches
the same number.

*(A `bn_only_dinov2_ft2_aug` run scored 0.3778 on caribbean and an earlier version of this file
called it the project best. It is excluded — `bn_only` is a no-op on a LayerNorm network, so that
run is a baseline run with a different random-number stream. See 7.4.)*

### 10.13 Why the DA methods fail — measured, not inferred

Section 11 explains the failure from theory (Zhao's bound). The augmented runs let us watch the
mechanism directly in the TensorBoard scalars. **The two method families fail for opposite
reasons.**

| run | total loss | cls loss | DA term | DA share | live `dom_acc` |
|---|---|---|---|---|---|
| coral, resnet | 0.3881 | 0.3761 | 0.0120 | **3.1 %** | — |
| coral, dinov2 | 0.3524 | 0.3414 | 0.0110 | **3.1 %** | — |
| dann, resnet | 1.1457 | 0.4569 | 0.6888 | **60.1 %** | 0.5413 |
| dann, dinov2 | 1.0735 | 0.3878 | 0.6857 | **63.9 %** | 0.5647 |
| cdan, resnet | 1.0783 | 0.4019 | 0.6764 | **62.7 %** | 0.5615 |
| cdan, dinov2 | 1.0247 | 0.3553 | 0.6694 | **65.3 %** | 0.5730 |

**DANN and CDAN: the adversarial game collapsed.** The domain loss sits at 0.669–0.689. The
binary cross-entropy of a discriminator guessing at random is **ln 2 = 0.693**, so it has
converged to 97–99 % of the way to chance, and `dom_acc` agrees at 0.54–0.57.

On its own that would read as successful alignment. The probe refutes it: an offline decision
tree reaches **0.70–0.73** on those same frozen features (10.11). The domains remain plainly
separable; the discriminator simply cannot see it. **It is too weak, and the features are not
aligned.** Meanwhile that near-useless term is consuming 60–65 % of the training loss, so most
of the gradient budget goes into noise. This shows up where you would expect — `dann_aug` has
the worst classification loss of any run (0.457 against the baseline's 0.381) and peaks at epoch
6 before decaying.

**CORAL: the objective converged and it did not help.** `train/coral_raw` falls from 0.0017 to
0.0003 and flattens — second-order statistics *are* matched. But the weighted term is
40 x 0.0003 = 0.012, **3.1 % of the total loss**, and even fully converged the probe still
separates those features at ~0.71. Matching covariances is not the same as matching
distributions.

**Two consequences:**

1. **Raising lambda was never going to work, and the lambda runs confirm it.** For DANN/CDAN the
   term already dominates the loss, so a larger lambda amplifies noise. For CORAL the distance is
   already ~0, so there is nothing left to minimise. Six runs at raised lambda, caribbean, one
   seed each:

   | run | raised | default | change |
   |---|---|---|---|
   | coral_r34_lam200 | 0.2188 | 0.2235 | −0.0047 |
   | coral_dinov2_ft2_lam200 | 0.2798 | 0.3236 | **−0.0438** |
   | dann_r34_lmax5 | 0.2043 | 0.2274 | −0.0231 |
   | dann_dinov2_ft2_lmax5 | 0.2905 | 0.2933 | −0.0028 |
   | cdan_r34_lmax5 | 0.1719 | 0.2083 | **−0.0364** |
   | cdan_dinov2_ft2_lmax5 | 0.3498 | 0.3130 | **+0.0368** |

   Five of six are worse or flat. The sixth is the single-seed run discussed in 10.4 that briefly
   looked like the best DA result in the project before the default CDAN cell was seeded; with one
   seed on one side and three on the other, it is not evidence. Treat "raising lambda does not
   help" as supported with that caveat stated.
2. **The DANN/CDAN fix is discriminator capacity, not lambda.** A wider/deeper discriminator or
   a separate higher `disc_lr`, targeting a `dom_acc` nearer the probe's 0.73. **We tested this —
   see 10.13a. It worked as alignment and did not work as adaptation.**

### 10.13a The strong discriminator — alignment improved, accuracy did not

The `discC` runs give DANN and CDAN a wider discriminator. This was the main open item out of
10.13, and the result is the most direct evidence in the project for the label-shift argument in
section 11. **The two ResNet-34 cells are 3 seeds; the two DINOv2 cells are still one seed each**
— on the DINOv2 rows read the direction, not the magnitude.

It worked as alignment. The probe (10.11) drops, substantially on DINOv2. These are seed-3
checkpoints on both sides, so they are like-for-like:

| run | probe, default | probe, discC | change |
|---|---|---|---|
| dann_dinov2_ft2_aug | 0.727 | **0.629** | −0.098 |
| cdan_dinov2_ft2_aug | 0.717 | **0.670** | −0.047 |
| cdan_aug | 0.722 | 0.710 | −0.012 |
| dann_aug | 0.698 | 0.705 | +0.007 |

`dann_dinov2_ft2_aug_discC` at 0.629 is the best-aligned model in the project — only 0.050 above
the 0.579 floor, which is as aligned as these features can get without destroying the class
information.

It did not work as adaptation. Caribbean macro-F1:

| run | default | discC | change | |
|---|---|---|---|---|
| dann_aug | 0.2912 ± 0.0040 | 0.2763 ± 0.0143 | −0.0149 | 1.0 sd — noise |
| cdan_aug | 0.2669 ± 0.0092 | 0.2802 ± 0.0116 | +0.0133 | 1.1 sd — noise |
| dann_dinov2_ft2_aug | 0.3055 ± 0.0077 | 0.3211 | +0.0156 | *1 seed* |
| cdan_dinov2_ft2_aug | 0.3305 ± 0.0139 | 0.3234 | −0.0071 | *1 seed* |

**On the two cells we seeded, the stronger discriminator changed nothing reliably in either
direction.** The sd multiples above use the wider of the two spreads in each comparison, which is
the conservative reading; against the tighter spread DANN would read 3.7 sd, but `dann_aug`'s
0.0040 is the tightest spread in the whole project and a multiple of it flatters the result.
Neither discC run reaches the plain augmented baseline (0.2993 ± 0.0115): CDAN is 0.019 below it,
DANN 0.023 below.

On the un-seeded DINOv2 pair the two runs still move in opposite directions despite both aligning
better, and neither reaches that backbone's augmented baseline (0.3545) either.

*(Seeding changed this table. At seed 3 alone the DANN cell read 0.2631, a −0.0281 drop that
looked like the largest single move in the discC set. Its three seeds are 0.2744 / 0.2631 /
0.2915 — seed 3 was simply the low draw. The CDAN cell went the other way, from +0.0024 to
+0.0133. Neither single-seed value survived, which is the fourth time in this project that a
one-seed difference reversed or vanished; see 10.4 and 10.12 for the others.)*

**This is the cleanest statement the project can make.** We cut the domain separability of the
features almost to its floor and the unseen-region score did not improve. The failure is therefore
*not* "we never managed to align the features" — on DINOv2 we did. Under this much label shift,
aligning them is not the thing that helps. That is Zhao's bound as a measurement rather than a
citation, and it is worth more in the report than the bound itself.

Seeding made this claim stronger, not weaker. With one seed the ResNet half looked like one small
gain and one large loss, which invites "so it is noisy, you cannot tell". With three seeds both
cells sit inside their own run-to-run spread and both stay below the plain augmented baseline.
"More discriminator capacity produced no reliable change" is a cleaner finding than two
contradictory single runs, and it is the one a reader will press on.

For the report this is the strongest version of the negative result: not "DA did not help", but
*the adversarial methods failed because the discriminator sat at chance while an offline probe
separated the same features at 0.73, and CORAL failed because its objective reached zero without
making the features any less separable.* That is a mechanism.

### 10.14 Checkpoint selection is not the explanation

Obvious objection: the DA runs peak early on `source_val` (epoch 6–7 for resnet DANN/CDAN against
epoch 22 for the baseline), so maybe `best.pt` is taken before DA has done its work.

**First check — had the ramp engaged?** Yes. At the selected epoch, lambda was already at 0.83
(dann), 0.89 (cdan), 1.00 (coral, which ramps over 5 epochs) and 0.98–0.99 for the DINOv2 runs.
DA was fully on.

**Second check — does target performance peak later than source_val?** Mostly no. Comparing the
epoch chosen on `source_val` with the epoch that maximises `target_test`:

- The target peak is **later** in only 4 of 10 runs.
- The worst case runs the other way: `cdan_dinov2_ft2_aug` is selected at epoch 12 but peaked on
  target at epoch **2**.
- Mean cost of honest selection: **0.0096**; max **0.0281**. DA runs do pay more (0.0121) than
  baseline/bn_only runs (0.0058), so source selection is mildly unkind to them.

**Third check — does oracle selection rescue DA?** Let every method cheat by picking the epoch
that maximises `target_test`:

| ResNet-34 | honest | oracle |
|---|---|---|
| baseline_aug | 0.5392 | **0.5475** |
| coral_aug | +0.0005 | **−0.0078** |
| bn_only_aug | −0.0131 | −0.0084 |
| dann_aug | −0.0097 | −0.0144 |
| cdan_aug | −0.0265 | −0.0246 |

On ResNet the plain baseline still wins — CORAL actually gets *worse* relative to it, because the
baseline had more headroom.

**An earlier version of this file claimed DA does something real on DINOv2 `target_test`**, based
on DANN beating the augmented baseline by +0.0079 at the honest checkpoint. With 3 seeds that is
0.5539 ± 0.0069 against 0.5467 ± 0.0026, a difference of +0.0072 or 1.4 of the baseline's sd —
noise. And without augmentation DANN is *worse* on that split (0.5471 vs 0.5572). The claim is
withdrawn: source-side checkpoint selection is not hiding a DA effect on either backbone.

**Oracle numbers are diagnostic only** and can never be the reported result — selecting with
target labels means the target set is no longer held out. Quote them as a clearly labelled upper
bound. The value of the check is that it closes off the "you picked the wrong checkpoint"
objection, which is precisely the audit Musgrave et al. (2021) argue most UDA papers skip.

**Limitation.** `eval.track_splits` is `[target_test]`, so this analysis cannot be done on the
caribbean `test` split — where the augmentation effect actually lives. Only `best.pt` and
`last.pt` are kept, so the per-epoch `test` curve is not recoverable from these runs. Add `test`
to `track_splits` for the seeded runs.

### 10.15 Paper 2's method, reproduced — and what beats it

Paper 2 (Mouradi & Kshirsagar) reports that unsharp-enhanced RGB plus domain adaptation performs
best. Its "domain adaptation" is **supervised fine-tuning on labelled target data** (7.6), so it
is not an unsupervised result and not directly comparable to the rest of this file. We
reproduced it as a two-stage pipeline (`scripts/run_paper2.sh`) to find out how our label-free
runs stand against it. 3 seeds each.

| Stage | Run | source_val | target_test | test (caribbean) |
|---|---|---|---|---|
| — | our baseline | 0.7116 ± 0.0039 | 0.5335 ± 0.0035 | 0.2168 ± 0.0045 |
| 1 | `src_unsharp` — unsharp preprocessing, source only | 0.7108 ± 0.0046 | 0.5272 ± 0.0066 | 0.2220 ± 0.0024 |
| 2 | `finetune_unsharp` — + fine-tune on labelled target | 0.6625 ± 0.0077 | 0.5036 ± 0.0056 | **0.3073** ± 0.0115 |

**The unsharp preprocessing contributes nothing.** Stage 1 against our plain baseline is +0.0052
on caribbean, 1.2 of the baseline's sd. On the other two splits it is slightly negative. The
paper's own margin for this component was +0.0036 from single runs (section 13), so our result
agrees with theirs in size — it is just that at that size it is indistinguishable from noise, and
we have the seeds to say so and they did not.

**The whole gain is the target labels.** Stage 2 adds +0.0853 over stage 1 on caribbean — 7.4x
the fine-tuned run's own spread (0.0115), and 35x stage 1's unusually tight 0.0024. Quote the
first figure; stage 1's sd is small enough that a multiple of it flatters the result. That is the
largest single effect any method produced in this project, and it required labelled target data,
which is the thing the rest of the project refuses to use.

**It pays for it on the splits it is not optimised for.** `finetune_unsharp` has the lowest
`source_val` of any fine-tuned run (0.6625) and loses 0.030 on `target_test` against our
baseline. It also selects its checkpoint on `target_val`, so its model selection uses target
labels too (contrast 8.1). It is not a valid UDA number and must be labelled as such.

**Our best label-free configuration beats it:**

| | caribbean | uses target labels |
|---|---|---|
| paper 2, reproduced (`finetune_unsharp`) | 0.3073 ± 0.0115 | **yes**, for training *and* checkpoint selection |
| ours (`baseline_dinov2_ft2_aug`) | **0.3545** ± 0.0153 | no |
| ours (`coral_dinov2_ft2_aug`) | **0.3549** ± 0.0081 | no |

+0.047, which is 4.1 of the paper method's own seed spread. **A better representation plus
photometric augmentation, with no target labels at all, beats unsharp preprocessing plus
supervised target fine-tuning.** That is the strongest positive claim in the project and it should
lead the comparison section of the report.

**One place the paper method genuinely wins.** It has the best minor-damage F1 of anything we
trained — 0.323 against our DINOv2 run's 0.271 and the baseline's 0.115 (10.8), and it is the only
run that predicts minor-damage at a rate within 3x of the truth (10.8). Target labels are how you
learn the target's class balance; nothing unsupervised recovered it. Say this rather than only
reporting that we beat them on macro-F1 — it identifies exactly what the labels bought.

### 10.16 Prior correction at inference — the headroom is real and unreachable

`scripts/prior_correct.py`. No training: it rescales the probabilities already in
`predictions_*.csv` by the ratio of the priors and re-scores.

    p_target(c | x)  proportional to  p_model(c | x) * pi_target(c) / pi_model(c)

Under the label-shift assumption (`p(x | y)` the same in both domains) this is the Bayes-optimal
correction. Three target priors, and the difference between them is the whole result:

| | uses target labels? | |
|---|---|---|
| `oracle` | **yes** — the split's true class shares | an upper bound, not a UDA result |
| `em` | no — EM-MLLS (Saerens et al. 2002) from the model's own predictions | a valid UDA result |
| `bbse` | no — Black Box Shift Estimation (Lipton et al. 2018) | a valid UDA result |

**`pi_model` is not the raw source prior and the choice matters.** Training used weighted
cross-entropy, which shifts the prior the model is calibrated to. The script reports the
correction under all three candidates; measured on our runs, `source` beats `sqrt` beats
`uniform` (0.277 / 0.268 / 0.254 on the baseline), so every number below uses `--pi-model
source`. Reading this wrong costs about 0.025 macro-F1, which is more than most of the DA effects
in this file.

**Headline, caribbean, 3 seeds:**

| group | before | oracle | em | bbse |
|---|---|---|---|---|
| baseline | 0.2168 ± 0.0045 | **0.2750** ± 0.0066 (+0.0582) | 0.1505 ± 0.0055 (−0.0663) | — |
| baseline_aug | 0.2993 ± 0.0115 | **0.3509** ± 0.0095 (+0.0516) | 0.2340 ± 0.0061 (−0.0653) | 0.2767 (−0.0226) |
| baseline_dinov2_ft2 | 0.3323 ± 0.0151 | **0.3931** ± 0.0115 (+0.0607) | 0.3447 ± 0.0190 (+0.0123) | 0.3339 (+0.0016) |
| baseline_dinov2_ft2_aug | 0.3545 ± 0.0153 | **0.4085** ± 0.0064 (+0.0540) | 0.3233 ± 0.0027 (−0.0312) | 0.3457 (−0.0088) |
| coral_dinov2_ft2_aug | 0.3549 ± 0.0081 | **0.4192** ± 0.0048 (+0.0642) | 0.2623 ± 0.0130 (−0.0926) | 0.3366 (−0.0184) |
| cdan_dinov2_ft2_aug | 0.3305 ± 0.0139 | **0.4219** ± 0.0162 (+0.0914) | 0.3226 ± 0.0297 (−0.0079) | 0.3302 (−0.0003) |
| finetune_unsharp | 0.3073 ± 0.0115 | 0.3112 ± 0.0143 (**+0.0040**) | 0.2524 ± 0.0150 (−0.0549) | — |

**1. The headroom is large.** Across all 24 three-seed groups the oracle gain is **+0.033 to
+0.095, median +0.053**. That is bigger than anything the backbone or augmentation bought on top
of each other, and it sits on top of every configuration.

**2. The one group with nothing to gain is the one that already used target labels.**
`finetune_unsharp` gains **+0.0040**, dead last of 24; everything else gains at least +0.033. It
is the only run fine-tuned on labelled target data, so it has already absorbed the target prior
and there is nothing left to correct. This is the best internal check in the project: the single
configuration that *should* show no gain shows no gain, which is what tells us the oracle number
is measuring the label-shift gap and not an artefact of the rescaling. Put it in the report.

**3. The headroom cannot be reached without labels.** EM is positive in **1 of 24** three-seed
groups, and that one (`baseline_dinov2_ft2`, +0.0123) is 0.6 sd — noise. BBSE is the same story:
near-zero on the DINOv2 runs, clearly negative on everything else, and undefined for six groups
because the confusion matrix is near-singular. **No label-free estimator produced a reliable gain
on any configuration.**

**4. Why EM fails, and what that measures.** `prior_correct.py` was validated on synthetic data
with label shift only and identical `p(x | y)`, using these same source and caribbean class
shares: there EM recovered the target prior to **0.055** total-variation error and gained +0.065,
against the oracle's +0.066. Same code on the real runs gives **0.659** TV error. On the
baseline it estimates the target as 23.9 / 0.6 / 0.0 / 75.5 % against a truth of 17.9 / 54.5 /
12.0 / 15.6 % — the model already over-predicts `destroyed` at 64.5 %, and EM reads that as
evidence the target *is* mostly destroyed and pushes it to 75.5 %. It amplifies the model's bias
instead of correcting it.

That is not an implementation problem, it is **a measurement of the label-shift assumption being
violated.** EM-MLLS only works if `p(x | y)` is the same in both domains. 10.2 already showed it
is not — the hazard effect is −0.267, meaning hurricane-damaged buildings genuinely look
different from tornado-damaged ones rather than merely occurring in different proportions. This
is the first time the project tests that assumption rather than inferring it, and it fails by an
order of magnitude.

EM does degrade gracefully with model quality, which is consistent with the same explanation:

| | mean EM gain, 3 seeds |
|---|---|
| ResNet-34 groups | **−0.077** |
| DINOv2 groups | −0.025 |

**5. The alignment methods' damage was mostly calibration, not representation.** The oracle gain
is largest for exactly the methods that did worst, and correcting the prior closes most of their
deficit — but never carries them past the baseline:

| DINOv2 + aug | vs baseline, before | vs baseline, after correction |
|---|---|---|
| CORAL | +0.0004 (0.0 sd) | +0.0107 (1.7 sd) |
| CDAN | −0.0240 (1.6 sd) | +0.0134 (0.8 sd) |
| DANN | **−0.0490 (3.2 sd)** | −0.0082 (0.7 sd) |

DANN goes from 3.2 sd below the baseline to 0.7 sd below it. So what the alignment losses mainly
broke was the predicted class distribution, not the features — which fits 10.13a, where the
features were well aligned and the score still did not move. **But none of the three ends up
reliably above the baseline** (1.7, 0.8 and 0.7 sd, against the 2 sd bar used elsewhere in this
file), so this reorders nothing. Report it as "their failure was mostly a calibration failure",
not as "prior correction rescues DA".

**6. Four numbers beat full target supervision.** Both rows below use target information, so this
is a fair comparison:

| | target information used | caribbean |
|---|---|---|
| paper 2 (`finetune_unsharp`) | every target label, for training *and* checkpoint selection | 0.3073 ± 0.0115 |
| `cdan_dinov2_ft2_aug` + oracle prior | **4 numbers** — the target class proportions | **0.4219** ± 0.0162 |

**+0.115.** Knowing roughly how the damage is distributed — the kind of figure a field situation
report gives you on day one — is worth far more than labelling individual buildings. That is the
most useful practical finding in the project and it should be in the conclusion.

**Caveats.** `oracle` uses target labels and is never a UDA result; label it every time it
appears. The `finetune_unsharp` row is computed against `pi_model = source`, which is the wrong
reference for a model fine-tuned on target data — its +0.0040 should be read as "nothing to gain"
rather than as a precise number. And prior correction only addresses the label-shift component;
10.2's hazard effect is a `p(x | y)` shift and nothing here touches it.

---

## 11. Why none of the methods worked

Both CORAL and DANN align the **marginal** feature distribution p(z). That implicitly assumes a
similar label distribution on both sides. Ours is not: minor-damage is 8.3 % of the source and
54.5 % of the caribbean test split.

Zhao et al. (ICML 2019) prove an information-theoretic **lower bound** on the joint
source + target error for any method that learns domain-invariant representations when the
marginal label distributions differ — "a fundamental tradeoff between learning invariant
representations and achieving small joint error". Forcing p(z_source) and p(z_target) together
while keeping source accuracy high raises the floor on target error.

CDAN was supposed to be the answer, because it conditions on the predicted class. It was the
worst performer. Conditioning on a *predicted* label does not estimate the target prior, and our
predictions on the target are themselves corrupted by the label shift, so the conditioning
signal is unreliable where it matters most.

The TVD numbers in 3.1 predicted all of this before any model was trained. State it that way in
the report: it was a prediction, not a post-hoc excuse.

**What the backbone result adds.** The same three methods failed on two very different
representations, while simply changing the representation gained +0.116 on caribbean. For this
problem, where the features come from matters far more than any alignment objective applied on
top of them. Photometric augmentation (10.12) says the same thing from another direction:
changing the *input* distribution gained +0.083 on ResNet-34, more than any alignment objective
managed on either backbone.

There is a sharper version of this. DINOv2's features are **more** domain-separable than
ResNet-34's — probe 0.766 against 0.750 (10.11) — and they transfer +0.116 better. If domain
separability were the quantity that mattered, that could not happen. Whatever makes DINOv2
transfer better, it is not that its features look more alike across domains.

**What 10.13 adds.** The argument above says alignment *should not* help under label shift. The
scalars say the alignment also largely **never happened** in the default runs: DANN/CDAN's
discriminator converged to chance (loss 0.67-0.69 vs ln 2 = 0.693) while an offline probe still
separated the same features at 0.70-0.75, and CORAL's objective reached ~0 without reducing
separability much. So there were two candidate reasons these runs failed — a theoretical ceiling,
and an optimisation that did not reach it.

**What 10.13a settles.** We removed the second reason and the result did not change. Giving
DANN/CDAN a stronger discriminator cut the probe from 0.727 to 0.629 on DINOv2, which is within
0.05 of the floor, and caribbean still did not reliably improve (two of four runs up, two down,
none reaching the plain augmented baseline). So the optimisation failure was real but it was not
what was holding the methods back. **The ceiling is the explanation.** This is a better position
for the report than "we could not tell the two apart" — we tested the fixable one, fixed it, and
the problem remained.

**What the per-event split adds (10.2).** The shift has two axes of roughly equal size: hazard
type (−0.267) and large-scale geography (−0.229). Geographic shift between US states is nil.
No method improved either axis, and the one thing that did help — the backbone — helped only on
the geographic axis and was slightly worse on the hazard axis.

The split also shows the Zhao tradeoff directly rather than by inference. Within `target_test`,
CORAL and CDAN *gain* about +0.009 on `tuscaloosa`, where the shift is negligible, and *lose*
0.013 to 0.046 on `michael`, where it is large. Alignment pays when there is little to align and
costs when there is a lot. That is the predicted behaviour, measured inside one split.

**What would actually address the label shift**, in order of cost:

1. **Prior correction at inference. Done — see 10.16, and the answer is instructive.** With the
   true target prior it is worth **+0.033 to +0.095** (median +0.053) on every configuration, so
   the label-shift headroom is real and large. With a prior estimated from the model's own
   predictions it is worth nothing: EM-MLLS is positive in 1 of 24 groups and that one is noise,
   and BBSE is no better. The headroom exists and is not reachable without labels, because
   estimating the prior needs `p(x | y)` to be domain-invariant and 10.2 says it is not.
2. **Seed ensemble.** Average the softmax of the three ft2 seeds. Free, and it is what the
   xView2 winners did.
3. **Importance-weighted DANN** — reweight the domain loss by estimated target class
   proportions. The direct patch for the Zhao result, and the one 10.13a points at: the
   discriminator is now strong enough that what it optimises is the thing to change, not how well
   it optimises it.
4. **Pseudo-label self-training** — likely to fail here: the pseudo-labels would mostly say
   "destroyed" and reinforce the existing bias. Worth mentioning as considered and rejected.

**The measured upper bound on what labels buy.** 10.15 gives this for free: fine-tuning on
labelled target data is worth +0.085 on caribbean, and most of it arrives as minor-damage F1
going from 0.115 to 0.323. Any unsupervised method's realistic target is somewhere below that,
and the best we managed label-free (0.355, via representation and input distribution) is already
past it by +0.047 — but by a different route, since our minor-damage F1 is still only 0.271. The
two approaches fix different parts of the problem.

---

## 12. Code conventions

- **Configs**: `configs/base.yaml` holds everything shared; each method file declares
  `_base_: base.yaml`. Command line (`--set`) beats file, file beats base.
- **Validation**: `src/config_schema.py` is a pydantic schema with `extra="forbid"`, so a typo
  stops the run instead of being silently ignored. The method section is a discriminated union,
  so a DANN key inside `coral.yaml` is an error.
- **Adding a method**: write a subclass of `Algorithm` in `src/algorithms/`, add one line to
  `REGISTRY`, one class to the schema union, and the name to `METHODS` / `TARGET_METHODS` in
  `src/data/crops.py`. `train.py` never mentions method names.
- **Run folders**: `runs/<group>/seed<N>_<timestamp>/`. Set `run.group` explicitly whenever a
  configuration differs from the plain method — otherwise a DINOv2 baseline lands in
  `runs/baseline/` next to the ResNet one and the summary averages them together.
- **Reproducibility**: the resolved config is saved into every run folder, `metrics.json`
  records the backbone and input size, and `crops/*/extract_info.json` records the crop and
  split parameters.

---

## 13. Papers used

| Paper | What we took |
| --- | --- |
| [Gerard et al., _A Simple, Strong Baseline for Building Damage Detection on xBD_ (2401.17271)](https://arxiv.org/html/2401.17271v1) | augmentation list, AdamW 2e-4 / wd 1e-6, class weights `1/f_c`, evidence that ResNet-34 suffices |
| [Mouradi & Kshirsagar, _Robust Building Damage Detection in Cross-Disaster Settings Using Domain Adaptation_ (2603.14694)](https://arxiv.org/html/2603.14694v1) | framing of with-DA vs without-DA; its DA is supervised fine-tuning |
| [Sun & Saenko, _Deep CORAL_ (1607.01719)](https://arxiv.org/pdf/1607.01719) | the CORAL loss and the batch covariance formula |
| [Ganin et al., _Domain-Adversarial Training of Neural Networks_ (1505.07818)](https://arxiv.org/pdf/1505.07818) | GRL, the objective, the lambda ramp |
| [Long et al., _Conditional Adversarial Domain Adaptation_ / CDAN (1705.10667)](https://arxiv.org/abs/1705.10667) | the multilinear map, entropy conditioning |
| [Zhao et al., _On Learning Invariant Representations for Domain Adaptation_ (ICML 2019)](https://arxiv.org/abs/1901.09453) | the lower bound that explains our negative result (section 11) |
| [Li et al., _Revisiting Batch Normalization For Practical Domain Adaptation_ / AdaBN (1603.04779)](https://arxiv.org/abs/1603.04779) | why BatchNorm statistics alone are a domain-adaptation method |
| [Oquab et al., _DINOv2_ (2304.07193)](https://arxiv.org/pdf/2304.07193) | the backbone; LVD-142M composition; patch-level feature quality |
| [Geirhos et al., _ImageNet-trained CNNs are biased towards texture_ (ICLR 2019)](https://arxiv.org/abs/1811.12231) | why ImageNet features may transfer badly across regions |
| [xView2 1st place solution](https://github.com/asmaemou/xview2_1st_place_solution) | how seeds are run and combined (equal-weight probability averaging) |

**On paper 1's augmentation claim.** Its abstract says unsharp-enhanced RGB with supervised DA
performs best, and that is true as a ranking — but the margin over plain RGB is **0.0036
macro-F1** (0.5552 vs 0.5516), from single runs with no seeds, on a test split of 10 % of 87
image pairs. Meanwhile DA itself is worth about +0.35. Across its augmentation configurations the
destroyed-class F1 swings from 0.0000 to 0.5156, which is instability, not a tuning curve.

Also note paper 1's "augmentations" are image _filters_ (unsharp, CLAHE, edge detection), while
paper 2's are _geometric_ transforms. We use paper 2's.

---

## 14. Problems hit (and fixes)

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: rasterio` with `(ecse552)` in the prompt | `python` resolved to a pyenv 3.8.5 shim, earlier in `PATH` | reorder the conda block after pyenv in `~/.zshrc` |
| `OMP: Error #15: Initializing libomp.dylib` | pip `torch` and conda-forge `llvm-openmp` each ship an OpenMP | reinstall torch from conda-forge |
| `ModuleNotFoundError: pkg_resources` from tensorboard | setuptools 81+ removed it | `conda install -n ecse552 "setuptools<81"` |
| tensorboard shows "No Runs" with empty cards | old pyenv TensorBoard 2.14 reading new event files | run it from the conda env |
| epoch lines missing from a redirected log | Python block-buffers stdout when redirected | `PYTHONUNBUFFERED=1`, or read `history.csv` |
| `--resume` wiped earlier epochs from `history.csv` | the loop started from an empty history and rewrote the file | load the existing CSV on resume; also restore `since_best` and the RNG states |
| `bn_only` crashed the epoch print with `KeyError: 'lambda'` | the print assumed any method logging `extra_loss` also logs `lambda` | make the lambda part conditional |
| results table silently showed only 3 of 4 methods | `METHOD_ORDER` in notebook cell 2 did not list `bn_only` | add it to `METHOD_ORDER` and `COLOR` |
| summary would have averaged frozen and ft2 DINOv2 together | grouping was by `(backbone, method)`, which they share | group by run folder instead |
| `SyntaxError: f-string: unmatched '['` in a helper script | nested same-type quotes in an f-string, legal only on Python 3.12+ | check scripts with `ast.parse(src, feature_version=(3,10))` |
| `--resume` crashed with `TypeError: RNG state must be a torch.ByteTensor` | `load_checkpoint` uses `map_location=device`, which moves **every** checkpoint tensor to MPS — including the RNG state, which `set_rng_state` requires on CPU as uint8 | `_cpu_byte()` in `train.py` moves the RNG states back before restoring. CPU-only machines never hit this |
| `ModuleNotFoundError: simsimd` after `conda install albumentations` | the conda-forge package does not pull in `simsimd` / `stringzilla`, which `albucore` imports | `python -m pip install --no-deps simsimd stringzilla` (both are dependency-free wheels) |
| albumentations rejecting `brightness_limit`, `gamma_limit`, … | AlbumentationsX 2.2+ renamed every `*_limit` to `*_range` with no deprecation, and installs under the same `albumentations` import name | pin `albumentations==2.0.8`; `build_albumentations()` now raises a readable error on 2.2+ instead of dying mid-epoch |
| a killed queue immediately started the next run | `pkill` hit the training process first, so the still-running `run.sh` moved on | kill `scripts/run.sh` **before** `src.train` |
| a crashed run vanished from `summarize.py` instead of showing as failed | it reads `metrics.json`, which is only written on a clean finish | use `scripts/progress.py`, which reads `history.csv` |
| three runs stopped at ~5 epochs instead of 25 | a `configs/base.yaml` edit reverted `optim.early_stop` to 1, and 10.7 shows validation loss turns up around epoch 5-8 | set it back to 0, delete the affected run folders, relaunch. Audit with a loop over `history.csv` row counts — a short run is otherwise invisible in `summarize.py` |
| `summarize.py` averaged `baseline`, `baseline_dinov2_ft2` and `baseline_frozen_r34` into one row | the group key fell back to `d["method"]`, which all three share | use `Path(f).parent.parent.name`, i.e. the run folder, as the group identity |
| notebook 04 crashed with `KeyError: 'source_val/macro_f1'` | `history.csv` only has columns for `eval.select_on` plus `eval.track_splits`, and `finetune_unsharp` selects on `target_val`, so it logs no `source_val` column at all | read the split from the config (`sel_split`/`sel_col` helpers in cell 2) instead of assuming `source_val` |
| `summarize.py --metric f1` crashed | the per-class keys are `f1/no-damage` etc., not `f1` | added a guard that prints the available metric names; use `scripts/per_class.py` for per-class tables |

### 14.1 Timing

25 epochs, Apple Silicon (MPS), batch 128:

| Configuration | minutes/run |
| --- | --- |
| ResNet-34 baseline | 26 |
| ResNet-34 bn_only | 33 |
| ResNet-34 coral / dann | 48 |
| DINOv2 frozen @126 | 71 |
| DINOv2 ft2 @126 | 87 |
| DINOv2 ft2 + coral / dann / cdan | 152–154 |

---

## 15. Things to be careful about in the report

1. **The hazard sub-type changes along with the region** (2.4). Do not claim a pure geographic
   shift. Run `scripts/per_event.py` and report the tornado-vs-hurricane split instead.
2. **Label shift is severe for caribbean** (TVD 0.567). Use the Zhao et al. bound to explain why
   marginal alignment struggles there, not hand-waving.
3. **The split seed was chosen for class balance before any training.** Say so explicitly.
4. **Model selection never uses target labels.** Say so explicitly; paper 1 did not.
5. **Report mean ± std against the baseline's own spread.** Do not compare single runs — our own
   seed-3-only CORAL result was inside the noise.
6. **Report the `bn_only` control** for the ResNet results. Without it, "CORAL helped" and
   "BatchNorm helped" cannot be told apart, and the honest answer is the second one.
7. **Say that no such control is needed on DINOv2** (LayerNorm has no running statistics). That
   is why the DINOv2 DA comparison is the cleaner one.
8. **Report fixed and broken counts**, not only net (10.9).
9. **State the DINOv2 caveats**: run at 126 rather than its native 224, two of three ft2 seeds
   peaked at the budget edge, and the DINOv2 DA runs are single-seed. All three make our DINOv2
   numbers a lower bound.
10. **Describe the shift by what we measured, not by the project title.** Within the wind
    category, two axes matter and they are similar in size: hazard type (−0.267) and
    large-scale geography (−0.229). Geographic shift between US states is nil (+0.001). Prefer
    "cross-event shift" to "cross-geographic shift" in the text.
11. **`hurricane-matthew` is the only non-US wind event in xBD.** The −0.229 geographic effect
    therefore rests on a single event and cannot be replicated inside this dataset. State it as
    a caveat, not a headline.
12. **"Geography, large" is not a pure geographic change.** It bundles country, building
    materials, building size (23 px against 41 px), varying GSD and a very different label
    distribution. Call it regional transfer.
13. **Say "wind-damage hurricanes", not "hurricanes"** (2.1). Two of xBD's four hurricane-named
    events are categorised as flooding and are not in our subset.
14. **Report the per-event split, not only the aggregate** (10.2). The aggregate `target_test`
    numbers average two opposite effects and look like flat noise as a result.
15. **Our numbers are not comparable to either paper's**: they do whole-image segmentation
    scored against the xView2 competition metric, we do building-crop classification.
16. **Every main-table number is 3 seeds. Of the ablations, the two ResNet `discC` cells are 3
    seeds and the rest are 1.** Still single-seed: the six λ×5 / λ=200 runs (10.13) and the two
    DINOv2 `discC` runs (10.13a). Label them wherever they appear, and do not put a single-seed
    number in the same table as a 3-seed mean without marking it.
17. **Do not claim augmentation helped both backbones** (10.12). ResNet +0.083 at 18 sd, DINOv2
    +0.022 at 1.5 sd. The honest version is that augmentation and the backbone are two routes to
    the same fix, so the second one adds little after the first.
18. **Report the strong-discriminator result, and what it means** (10.13a). We cut domain
    separability almost to its floor and caribbean did not improve. That turns the label-shift
    bound from a citation into a measurement, and it is the single most defensible thing in the
    project. It is also the answer to "did you just not train it hard enough".
19. **Report the checkpoint-selection control** (10.14). "Maybe you picked the wrong epoch" is
    the first thing a reader will ask about a negative DA result, and we can answer it: cost
    ≤0.028, and DA still loses under oracle selection on both backbones. Label oracle numbers
    clearly as not a valid UDA result.
20. **Augmentation and the backbone fix different axes, and neither fixes hazard** (10.12).
    The backbone helps large-scale geography, augmentation helps appearance, and the
    hurricane-vs-tornado gap is still untouched by everything we tried.
21. **`bn_only` on DINOv2 is a no-op and is excluded** (7.4). If anyone asks why there is no
    BatchNorm control in the DINOv2 tables, that is the answer. Do not report the
    `bn_only_dinov2_ft2_aug` run's 0.3778 — it is a baseline run with a different seed.
22. **Paper 2's method uses target labels for both training and checkpoint selection** (10.15).
    Label it clearly whenever its 0.3073 appears next to our unsupervised numbers, and say that
    the unsharp preprocessing component is worth +0.005, i.e. nothing.
23. **State the chance level** (section 9). Uniform-random macro-F1 on caribbean is ≈0.226; the
    ResNet baseline scores 0.2168. The baseline transfers nothing to the unseen region, and that
    is a cleaner framing of the problem than any percentage drop.
24. **Probe numbers have a floor, and it is not 0.5** (10.11). source:target is 0.579. Quoting
    "0.73 against chance 0.5" overstates how unaligned the features are; quote the distance above
    the floor instead.

---

## 16. Open items

**Done since the last revision of this file:**

- [x] **Prior correction at inference** (10.16), including a synthetic validation of the
      estimator and a measurement that the label-shift assumption is violated.

- [x] **Seeds 1 and 14 for every augmented run.** 78 runs, 33 groups; every main-table cell is
      3 seeds. This changed two conclusions — see 10.12 and 10.4.
- [x] **Re-run `domain_probe.py` on the final checkpoints** (10.11), with the probe floor
      computed (0.579 / 0.784).
- [x] **A stronger discriminator for DANN/CDAN** (10.13a). It aligned the features much better
      and did not improve caribbean. This is now a result, not an open item.
- [x] **Per-class F1 for every group** (10.8), which closed the CDAN question in 10.5.
- [x] **Paper 2 reproduced** as a two-stage pipeline (10.15).
- [x] **3 seeds for CDAN on ResNet** and for `baseline_frozen_r34`, both of which were missing or
      single-seed in the tables.

**Still open, in order of value per hour:**

- [x] **Prior correction at inference** — done, 10.16. Oracle +0.053 median, label-free
      estimators fail. This also closes "attack the minor-damage class": the gap is reachable
      only with target information.
- [ ] **Seed ensemble** — average the softmax of the three DINOv2 ft2 seeds. No training, and it
      is what the xView2 winners did.
- [ ] **Add `test` to `eval.track_splits`** so the caribbean curve is logged per epoch. Without
      it 10.14's analysis cannot be repeated on the split where augmentation actually matters.
      Cheap, but it needs a re-run to be useful.
- [ ] **Seeds for the two DINOv2 `discC` runs** (10.13a). The ResNet pair is now 3 seeds and both
      cells came back as noise. `dann_dinov2_ft2_aug_discC` is the one still carrying weight — it
      holds the probe 0.727 → 0.629 drop — and two more seeds would close the argument entirely.
      ~5 h on this hardware (`SEEDS="1 14" bash scripts/run.sh disc_strong`, DINOv2 half).
- [ ] DINOv2 at 224 on Colab — the biggest untried lever, needs a GPU. Our 126-px numbers are a
      lower bound.
- [ ] **CORAL lambda check on DINOv2** — `lambda_weight: 40` was tuned on different features. Low
      priority: 10.13 shows the CORAL distance already converges to ~0, and the λ=200 run was
      worse.
- [ ] A milder photometric setting (`WITH_AUG=mild`) — the current set is strong, and
      `CoarseDropout` at p=0.2 can erase the roof damage that carries the label on a 64 px crop.
- [ ] Optional ablations: `fusion=concat`, `class_weights=sqrt`, `vit_pool=cls`.
