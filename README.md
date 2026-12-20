# Torn Bangla Letters

Recognizing handwritten Bangla characters from torn paper fragments.

![Four handwritten Bangla letters, each shown whole and then torn into 2, 3 and 4 pieces by the tear simulator](docs/torn-letters.png)

*Four test-set letters, whole and torn into 2, 3 and 4 pieces by the simulator. Can a model still tell which letter it was?*

Given 2, 3 or 4 pieces of a torn letter, can we still tell which of the 50 basic Bangla letters it was? This repo contains a tear simulator, fixed torn-letter benchmarks built from [BanglaLekha-Isolated](https://data.mendeley.com/datasets/hf6sf8zrkc/2), and a comparison of three ways to use the pieces:

1. **Single piece:** classify one fragment on its own (E1, E2).
2. **Fuse pieces:** classify all fragments together, either by averaging per-piece predictions or with a set model over all pieces (E3).
3. **Reassemble pieces:** put the fragments back together first, then classify (E4).
## Status

| Experiment | State |
|---|---|
| Idea and options study | From Apr 2026, local notes (not in this repo) |
| E0–E4 on simulated tears | Done from Nov 2026, full data, one seed (0) |
| Extra seeds (error bars) | Not done |
| E5, real torn-paper photos | Code is ready and tested on synthetic photos; **no real data collected yet** |

**All tears so far are simulated.** The results below say nothing yet about real torn paper.

## Results

Top-1 accuracy (%) on the held-out test split (9,879 letters, 50 classes, writer-disjoint from training). Sampling noise is about ±0.5 points, except the E4 real-jigsaw row (300 random letters), where it is ±3–6 points. One training seed, so differences under about 1 point should not be over-read.

| Method | 2 pieces | 3 pieces | 4 pieces |
|---|---|---|---|
| E0 whole letters (E0 model, no tearing) | 95.8 | | |
| E1 one random piece, model trained on whole letters | 31.6 | 16.5 | 10.2 |
| E1 most-ink piece, model trained on whole letters | 48.9 | 35.5 | 24.4 |
| E2 one random piece, model trained on torn pieces | 71.8 | 53.2 | 41.9 |
| E2 most-ink piece | 81.8 | 75.8 | 67.6 |
| E3 average of per-piece predictions (E2 model) | 89.4 | 86.3 | 82.1 |
| E3 set model, mean pooling | 94.4 | 93.3 | 92.2 |
| E3 set model, max pooling | **94.7** | **93.7** | **92.3** |
| E3 set model, attention pooling | 94.5 | **93.7** | 92.0 |
| E4 perfect reassembly (oracle layout, E2 model) | 94.4 | 93.5 | 92.6 |
| E4 real jigsaw reassembly (E2 model, 300 letters) | 90.3 | 66.3 | 48.0 |

![Grouped bar chart of top-1 accuracy for 2, 3 and 4 pieces. The set model scores 95, 94 and 92 percent, close to the 96 percent for an untorn letter. Real jigsaw reassembly drops from 90 to 66 to 48 percent.](docs/results.png)

Main findings:

- A model trained on whole letters (E1) collapses on fragments. Training on torn pieces (E2) helps a lot.
- Looking at all pieces together (E3 set model) reaches about the same accuracy as perfect reassembly, **without reassembling anything**.
- The set model's pooling choice (mean, max, attention) makes no meaningful difference.
- The simple geometric jigsaw matcher (E4 real) works for 2 pieces but fails on 3–4. It is a greedy matcher, not a learned one, so it is a weak reassembly baseline.
- Validation and test results agree to within about 1 point, so there is no sign of over-tuning to the validation split.

## Limitations

- The tears are produced by a simulator. Real paper tears (fibres, folds, lighting, phone photos) will differ, and the real-world gap is untested.
- One training seed, no error bars across seeds.
- One dataset (BanglaLekha-Isolated, 50 basic letters, clean scans), one backbone (ResNet18), isolated characters only.
- The reassembly baseline is a greedy geometric matcher, scored on 300 letters per piece count.

## Trained models

The five trained models (E0, E2 and the three E3 set models, ResNet-18, seed 0) are on Hugging Face: https://huggingface.co/author00/torn-bangla-letters-resnet18 (MIT). Checkpoints are not stored in this repo. The model card shows how to load them with `src/models.py`.

## Setup

Python 3.10+ and PyTorch (developed on Python 3.14, torch 2.15, on an Apple Silicon Mac using the `mps` backend; `PYTORCH_ENABLE_MPS_FALLBACK=1` was set). Needed packages: `torch`, `torchvision`, `numpy`, `scipy`, `Pillow`, `matplotlib`.

## Data

The dataset is not included in this repo. Download BanglaLekha-Isolated from the link above (check its license and cite it if you use it), then run from the repo root:

```bash
python src/prep.py --src /path/to/BanglaLekha-Isolated/Images   # default: ~/Downloads/BanglaLekha-Isolated/Images
```

This keeps classes 1–50 (the basic letters), inverts the images to dark ink on white, and splits them 80/10/10 into `data/{train,val,test}` by writer, so no writer appears in two splits (79,159 / 9,912 / 9,879 images). Add `--dst data_dry --writers-per-split 32,4,4` to build a small slice for a quick dry run.

## Reproducing the results

Training used ResNet18 with the max-pool kept (`resnet18mp`), 30 epochs, batch 256, seed 0. On a fanless MacBook Air each run takes roughly 2 h, and each set model about 2–2.5 h.

```bash
# 1. Fixed torn benchmarks (2, 3 and 4 pieces) for val and test
python src/make_bench.py --data data --split val  --out bench    # writes bench/val_2p, val_3p, val_4p
python src/make_bench.py --data data --split test --out bench    # writes bench/test_2p, test_3p, test_4p

# 2. E0: whole letters
python src/train.py --data data --mode intact --model resnet18mp \
  --epochs 30 --batch 256 --patience 8 --seed 0 --out runs/e0_resnet18mp_s0

# 3. E2: half of the training images torn on the fly
python src/train.py --data data --mode torn --torn-p 0.5 --realism full --model resnet18mp \
  --epochs 30 --batch 256 --patience 8 --seed 0 --out runs/e2_resnet18mp_s0

# 4. E3: set model over all pieces, started from the E2 model (repeat with --pool max / attn)
python src/train.py --data data --mode set --pool mean --model resnet18mp \
  --init runs/e2_resnet18mp_s0/best.pt --epochs 10 --batch 128 --lr 3e-4 --seed 0 \
  --out runs/e3_mean_resnet18mp_s0

# 5. Evaluate (E0 / E1 / E2 / E3 / E4); see `python src/eval.py -h` and its subcommands
python src/eval.py intact     --ckpt runs/e0_resnet18mp_s0/best.pt --data data --split test --name e0_test --experiment E0
python src/eval.py pieces     --ckpt runs/e2_resnet18mp_s0/best.pt --bench bench --split test --name e2_test --experiment E2
python src/eval.py fusion     --ckpt runs/e2_resnet18mp_s0/best.pt --set-ckpts runs/e3_*/best.pt --bench bench --split test --name e3_test --experiment E3
python src/eval.py reassemble --ckpt runs/e2_resnet18mp_s0/best.pt --bench bench --split test --how real oracle intact --limit 300 --name e4_real300_test --experiment E4
```

Checkpoints and result files are not tracked in git (`runs/`, `results/` and `bench/` are in `.gitignore`), so rerun the steps above to regenerate them. Run all scripts from the repo root.

## Code (`src/`)

| File | Purpose |
|---|---|
| `prep.py` | Invert images and split by writer |
| `tear.py` | Tear simulator |
| `make_bench.py` | Fixed torn test benchmarks |
| `data.py` | Datasets and loaders (intact, torn, fragment sets) |
| `models.py` | Small CNN, ResNet18 (1 channel), set fusion model |
| `train.py` | Training: `--mode intact` (E0), `torn` (E2), `set` (E3) |
| `eval.py` | Evaluation: `intact`, `pieces` (E1/E2), `fusion` (E3), `reassemble` (E4) |
| `reassemble.py` | Geometric reassembly of fragments (E4) |
| `real_prep.py` | Photos of real torn pieces → benchmark format (E5) |
| `make_form.py` | Printable A4 collection form |
| `make_fake_photos.py` | Synthetic photos for testing `real_prep.py` |

## Real torn-paper test (E5, planned)

`make_form.py` prints an A4 form with 50 boxes, one per letter. The intended protocol is: writers fill the form, the boxes are cut apart and torn by hand into 2–4 pieces, and the pieces are photographed on a plain blue or green cloth. `real_prep.py` then segments the photos into the same benchmark format used above, so the existing models can be evaluated unchanged. See [PLAN.md](PLAN.md) for the full research plan.

## Figures

The sample letters in the images above come from BanglaLekha-Isolated and the pieces from this repo's tear simulator. The chart plots the numbers in the results table.

## Citation and license

The code is released under the [MIT License](LICENSE). The BanglaLekha-Isolated dataset is not covered by it and has its own terms. If you use the data, cite BanglaLekha-Isolated (Biswas et al., Mendeley Data / Data in Brief).
