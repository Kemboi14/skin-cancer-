# skin-cancer- : dermoscopic skin-lesion classification (HAM10000)

> [!CAUTION]
> **Research and education only. This is not a medical device.**
> This software has not been clinically validated or approved by any regulator
> (FDA, CE/UKCA, or any other). It must **not** be used to diagnose, screen
> for, or rule out skin cancer or any other condition. Its outputs can be
> wrong, including for melanoma, and a low "melanoma" probability does **not**
> mean a lesion is safe. **If you are worried about a skin lesion, see a
> dermatologist or other qualified clinician.**

A small, CPU-friendly, honest transfer-learning pipeline for classifying
dermoscopic images into the 7 diagnostic categories of the
[HAM10000](https://doi.org/10.7910/DVN/DBW86T) dataset:

| code    | diagnosis                                                     |
|---------|---------------------------------------------------------------|
| `akiec` | Actinic keratosis / intraepithelial carcinoma (Bowen's disease) |
| `bcc`   | Basal cell carcinoma                                          |
| `bkl`   | Benign keratosis-like lesion                                  |
| `df`    | Dermatofibroma                                                |
| `mel`   | Melanoma                                                      |
| `nv`    | Melanocytic nevus                                             |
| `vasc`  | Vascular lesion                                               |

What is in the box:

- `skin-prepare` - downloads HAM10000 from the official Harvard Dataverse
  record (MD5-verified), extracts/resizes images, and writes a
  **lesion-level** train/val/test split.
- `skin-train` - fine-tunes an ImageNet-pretrained [timm](https://github.com/huggingface/pytorch-image-models)
  backbone (default `mobilenetv3_large_100`; `efficientnet_b0` or any timm
  model via `--arch`) with class-imbalance handling.
- `skin-evaluate` - balanced accuracy, per-class precision/recall/F1,
  confusion matrix, macro one-vs-rest AUC, melanoma sensitivity/specificity.
- `skin-predict` - command-line inference returning class probabilities.
- `skin-demo` - a Gradio web demo with the disclaimer shown prominently.
- Fast CPU-only tests on a synthetic smoke dataset, and CI (ruff + pytest).

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 and all dependencies
are pinned in `pyproject.toml` / `uv.lock`; PyTorch comes from the CPU-only
wheel index, so no GPU or CUDA is needed.

```bash
git clone https://github.com/Kemboi14/skin-cancer-.git
cd skin-cancer-
uv sync                 # core + dev tools
uv sync --extra demo    # additionally installs Gradio for the web demo
```

If you have an NVIDIA GPU, delete the `[tool.uv.sources]` / `[[tool.uv.index]]`
tables in `pyproject.toml` and run `uv lock && uv sync` to get CUDA wheels;
`skin-train --device auto` picks the GPU up automatically.

## Data

**Source:** Tschandl P., Rosendahl C., Kittler H. *The HAM10000 dataset, a
large collection of multi-source dermatoscopic images of common pigmented skin
lesions.* Scientific Data 5, 180161 (2018).
[doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161).
Data hosted on Harvard Dataverse:
[doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T) (also part of the
ISIC 2018 challenge, Task 3).

**Licence:** the images and metadata are licensed
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(attribution, **non-commercial**). This repository does **not** contain or
redistribute any HAM10000 images; the prepare script downloads them from the
official source onto your machine, and by running it you accept that licence.
Trained weights are derived from the data, so treat them as non-commercial
too. The MIT licence below covers the code only.

```bash
uv run skin-prepare                       # ~2.8 GB download, then extract + split
# already have the archives? put HAM10000_images_part_{1,2}.zip and
# HAM10000_metadata.csv in one folder and run:
uv run skin-prepare --download-dir /path/to/folder --skip-download
```

This writes `data/ham10000/images/` (images resized so the short side is
300 px, which makes CPU training much faster; `--resize 0` keeps the 600x450
originals) and `data/ham10000/splits.csv`.

### Why a lesion-level split matters

HAM10000 has 10,015 images but only 7,470 distinct lesions: many lesions were
photographed more than once (`lesion_id`). Splitting images at random puts
near-identical photos of the same lesion in both train and test, which
inflates test scores. `split_by_lesion` uses `StratifiedGroupKFold` grouped by
`lesion_id` and stratified by diagnosis, so no lesion spans two splits and
every class appears in every split (about 70/15/15 by images). The training
script re-checks this with `assert_no_lesion_leakage` before it starts.

With the default seed (42) the split is:

| split | akiec | bcc | bkl | df | mel | nv   | vasc | images | lesions |
|-------|------:|----:|----:|---:|----:|-----:|-----:|-------:|--------:|
| train |   234 | 367 | 785 | 81 | 795 | 4789 |  101 |   7152 |    5335 |
| val   |    47 |  73 | 157 | 17 | 159 |  958 |   21 |   1432 |    1068 |
| test  |    46 |  74 | 157 | 17 | 159 |  958 |   20 |   1431 |    1067 |

## Training

```bash
uv run skin-train --epochs 10 --output-dir runs/mobilenetv3_e10
```

Key choices (all overridable, see `uv run skin-train --help`):

- **Backbone:** ImageNet-pretrained `mobilenetv3_large_100` at 224 px with a
  zero-initialised 7-way head. `--arch efficientnet_b0` also works; it was
  ~1.7x slower per training step on the CPU used here.
- **Class imbalance:** about 67% of images are `nv` and only ~1% are `df`.
  The default `--balance loss` uses inverse-frequency class weights in the
  cross-entropy (so every class contributes equally, matching the balanced
  accuracy objective); `--balance sampler` oversamples rare classes instead;
  `--balance-power 0.5` softens the weights.
- **Augmentation:** random resized crop, flips, rotation and mild colour
  jitter (colour is a diagnostic cue, so it is kept mild).
- **Optimisation:** AdamW, linear warm-up then cosine decay, label smoothing 0.1.
- **Model selection:** the checkpoint with the best *validation* balanced
  accuracy is kept (`best.pt`); the test split is evaluated exactly once at
  the end, with that checkpoint.

Outputs in `--output-dir`: `best.pt`, `last.pt`, `config.json`,
`splits_used.csv`, `history.json`, `metrics_val.json`, `metrics_test.json`.

## Evaluation

```bash
uv run skin-evaluate --checkpoint runs/mobilenetv3_e10/best.pt --split test \
    --output runs/mobilenetv3_e10/eval_test.json
```

Plain accuracy is printed but is a poor headline number here: always guessing
"nevus" scores about 0.67. Look at **balanced accuracy** (mean per-class
recall), **melanoma sensitivity** and the confusion matrix.

## Results

One real training run, done on CPU only (8-thread desktop, no GPU, about
8-10 minutes per epoch, ~1.5 h total) with the code at commit `a70646a` and
the default split (seed 42):

```bash
uv run skin-prepare                                   # default: resize short side to 300 px
uv run skin-train --epochs 10 --output-dir runs/mobilenetv3_e10 --num-workers 4
```

Backbone `mobilenetv3_large_100` (ImageNet-pretrained), 224 px, inverse-frequency
weighted loss. The best validation balanced accuracy came at epoch 5, and that
checkpoint was evaluated once on the held-out **test** split (1,431 images /
1,067 lesions, none of which appear in train or val):

| metric (test split)        | value  |
|----------------------------|-------:|
| balanced accuracy          | 0.710  |
| accuracy                   | 0.663  |
| macro F1                   | 0.538  |
| macro one-vs-rest AUC      | 0.906  |
| melanoma sensitivity       | 0.679 (108 / 159) |
| melanoma specificity       | 0.899  |
| melanoma AUC (mel vs rest) | 0.902  |

| class | precision | recall | support |
|-------|----------:|-------:|--------:|
| akiec | 0.397 | 0.674 |  46 |
| bcc   | 0.670 | 0.878 |  74 |
| bkl   | 0.740 | 0.471 | 157 |
| df    | 0.056 | 0.647 |  17 |
| mel   | 0.456 | 0.679 | 159 |
| nv    | 0.962 | 0.668 | 958 |
| vasc  | 0.333 | 0.950 |  20 |

Confusion matrix on test (rows = true, columns = predicted):

```
        akiec    bcc    bkl     df    mel     nv   vasc
akiec      31      6      3      2      2      2      0
bcc         3     65      1      1      0      1      3
bkl        26     11     74      4     31      7      4
df          2      4      0     11      0      0      0
mel         9      4      5     13    108     15      5
nv          7      6     17    166     96    640     26
vasc        0      1      0      0      0      0     19
```

How to read this honestly:

- **About 1 in 3 melanomas in the test set (51 / 159) were missed.** That alone
  rules out any use in screening or triage.
- Validation balanced accuracy at the selected epoch was 0.774. Test is lower
  (0.710) because the checkpoint was picked on validation, so validation is
  optimistic. Report test numbers.
- Full inverse-frequency weighting pushes the model toward rare classes: high
  recall for `df`/`vasc`/`akiec` but very low precision (166 nevi were called
  dermatofibroma). Plain accuracy (0.66) is below the 0.67 "always nevus"
  baseline as a result. `--balance-power 0.5`, more epochs, a larger backbone,
  or threshold tuning on validation would trade this off differently.
  None of these were tried here.
- This is one run with one seed and no confidence intervals. With 17 `df` and
  20 `vasc` test images, per-class numbers for rare classes are very noisy.
- These numbers are well below published ISIC 2018 challenge results, which
  used larger models, higher resolution, ensembles and external data.

The weights are not committed (size, and the CC BY-NC data licence). Run the
commands above to reproduce. Expect small differences from thread scheduling
and library versions.

## Inference CLI

```bash
uv run skin-predict --checkpoint runs/mobilenetv3_e10/best.pt path/to/image.jpg
uv run skin-predict --checkpoint runs/mobilenetv3_e10/best.pt --json a.jpg b.jpg
```

Prints the disclaimer and the probability of each of the 7 classes (they sum
to 1). From Python:

```python
from skinlesion.predict import Predictor

probs = Predictor("runs/mobilenetv3_e10/best.pt").predict("image.jpg")
```

## Web demo

```bash
uv sync --extra demo
uv run skin-demo --checkpoint runs/mobilenetv3_e10/best.pt   # http://127.0.0.1:7860
```

The page shows the medical disclaimer above and below the classifier. Images
are processed in memory and not stored. `--share` creates a public Gradio
link; think carefully before exposing a medical-looking tool publicly.

## Limitations and bias

Please read these before drawing any conclusion from the model.

- **Skin tone bias.** HAM10000 was collected in Austria (Vienna) and
  Australia (Queensland) and is overwhelmingly drawn from people with lighter
  skin (Fitzpatrick types I-III); skin type is not even recorded. Performance
  on darker skin is **unknown and likely worse**, and melanoma presents
  differently (e.g. acral lentiginous melanoma on palms, soles and nails) in
  populations that are under-represented here.
- **Dermoscopy only.** The model is trained on dermoscopic images taken with
  a dermatoscope. Ordinary phone or camera photos are out of distribution and
  predictions on them are meaningless.
- **Closed label set.** It can only answer with one of 7 categories. It will
  confidently assign *some* label to anything, including non-lesions, other
  cancers (e.g. squamous cell carcinoma beyond Bowen's disease), or images
  that are not skin at all. Probabilities are not calibrated risk estimates.
- **Label noise and selection bias.** About half the diagnoses are
  histopathology-confirmed; the rest come from follow-up, expert consensus or
  confocal microscopy. Lesions were selected for imaging and archiving, which
  is not the same as the population seen in primary care.
- **Single dataset, no external validation.** Held-out metrics come from a
  split of the same dataset (same clinics, devices and protocols). Expect
  lower performance on other sources (other ISIC collections, other clinics).
- **No clinical context.** Clinicians use history, change over time, palpation
  and the rest of the skin; this model sees one cropped image.

## Development

```bash
uv run pytest            # fast, CPU-only, no downloads
uv run ruff check .
uv run ruff format --check .
uv run skin-prepare --smoke --data-dir data/smoke   # synthetic end-to-end run
uv run skin-train --metadata data/smoke/splits.csv --image-dir data/smoke/images \
    --no-pretrained --arch mobilenetv3_small_050 --image-size 64 --epochs 1 \
    --num-workers 0 --output-dir runs/smoke
```

The tests generate a synthetic, HAM10000-shaped dataset of random images and
use a tiny randomly initialised backbone, so they check plumbing
(no lesion leakage between splits, tensor shapes, a training step, that
predictions are a probability vector summing to 1, metric correctness), not
model quality.

```
src/skinlesion/
  constants.py   labels, class names, disclaimer text
  prepare.py     download / extract / split  (skin-prepare)
  data.py        metadata validation, lesion-level split, Dataset, smoke data
  transforms.py  train / eval preprocessing
  model.py       timm backbone, checkpoint save/load
  train.py       training loop (skin-train)
  metrics.py     balanced accuracy, melanoma sensitivity, confusion matrix
  evaluate.py    evaluate a checkpoint (skin-evaluate)
  predict.py     inference API + CLI (skin-predict)
  app.py         Gradio demo (skin-demo)
```

## Licence and citation

Code: [MIT](LICENSE). Data: CC BY-NC 4.0 - if you use HAM10000, cite

> Tschandl P., Rosendahl C., Kittler H. The HAM10000 dataset, a large
> collection of multi-source dermatoscopic images of common pigmented skin
> lesions. *Sci. Data* 5, 180161 (2018). doi:10.1038/sdata.2018.161
