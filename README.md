# Torn Bangla Letters

Recognizing handwritten Bangla characters from torn paper fragments.

Uses the 50 basic letters of [BanglaLekha-Isolated](https://data.mendeley.com/datasets/hf6sf8zrkc/2). The dataset is not included in this repo; download it, then run from the repo root:

```bash
python src/prep.py --src /path/to/BanglaLekha-Isolated/Images   # default: ~/Downloads/BanglaLekha-Isolated/Images
```

This inverts the images to dark ink on white and splits them 80/10/10 into `data/{train,val,test}` by writer, so no writer appears in two splits. Add `--dst data_dry --writers-per-split 32,4,4` to build a small slice for a dry run.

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

Run all scripts from the repo root, e.g. `python src/train.py --data data --mode intact --out runs/e0`.

See [PLAN.md](PLAN.md) for the full research plan.
