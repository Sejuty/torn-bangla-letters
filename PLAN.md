# Plan: Recognizing Torn Handwritten Bangla Characters

Status: draft for review · 2026-11-12

---

## 1. Research question

**Main question:** How much does tearing hurt recognition of handwritten Bangla characters, and how much accuracy can we win back?

Sub-questions, each answered by one experiment:

| # | Question | Experiment |
|---|---|---|
| Q1 | How accurate is a standard model on intact letters? | E0 baseline |
| Q2 | How badly does that model fail on torn pieces? | E1 degradation |
| Q3 | Does training on simulated tears fix most of it? | E2 tear-aware training |
| Q4 | If we have *all* the pieces but don't know how they fit, can we read the letter without reassembling it? | E3 multi-fragment fusion |
| Q5 | Does reassembling first, then reading, beat Q4? | E4 reassemble-then-read |
| Q6 | Do results on simulated tears hold on real torn paper? | E5 real-world test |

**Claimed contribution (novelty):** Prior work either reassembles fragments (Paixão, Abitbol, Bordeaux, Dunhuang) or recognizes Bangla characters (Alom et al.), but nobody combines the two for Bangla. We contribute:
1. A tear simulator plus a benchmark built from BanglaLekha.
2. A small real torn-paper test set.
3. A comparison of the three strategies: single piece, fused pieces, and reassembled pieces.

---

## 2. What exists now

| Item | State |
|---|---|
| `data/{train,val,test}/01..50/` | Done. 79,159 / 9,912 / 9,879 images, inverted to dark ink on white, split by writer (0 writer overlap) |
| `prep.py` | Done. Reproducible (seed 0) |
| Hardware | **MacBook Air M4** (16 GB+ RAM), training on the `mps` GPU backend. Fanless: long runs slow down as it heats up |
| PyTorch | Not installed on the Mac yet |

Apple Silicon shares memory between CPU and GPU, so an 8 GB+ Mac handles ResNet18 at 64×64, batch 256, easily.

---

## 3. Phases

### Phase 0: Environment (½ day)
- Copy `prep.py`, `PLAN.md` and `data/` (393 MB) to the Mac, or copy the raw BanglaLekha zip and rerun `prep.py` (same seed → identical split).
- Create a venv on the Mac and install `torch`, `torchvision`, `numpy`, `pillow`, `scikit-learn`, `matplotlib` and `pandas`. The plain `pip install torch` already includes Apple GPU (MPS) support.
- Check that `torch.backends.mps.is_available()` is True.
- Write all code device-agnostic: pick `cuda`, else `mps`, else `cpu`. The same scripts then run on the Mac, Colab or this Linux box.
- MPS gotchas:
  - A few ops aren't implemented on MPS. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` so they run on the CPU instead of crashing.
  - Use `num_workers` of about 4 in the DataLoader.
  - Results are slightly less deterministic than on CUDA, which is another reason to report 3 seeds.

### Phase 1: Baseline on intact letters (E0) (2–3 days)
- **Preprocessing:** pad each image to a square (white padding, so the letter isn't stretched), then resize to 64×64 and convert to grayscale.
- **Light augmentation:** ±10° rotation, small shifts and scaling. No flips, because flipping changes Bangla letters.
- **Models:**
  - Small custom CNN (4 conv blocks), a quick sanity check.
  - ResNet18 adapted to 1 channel with a smaller first layer, the main model.
- **Training:** AdamW, cosine learning-rate schedule, about 30 epochs, early stopping on val accuracy.
- **Report:** top-1, top-5 and a confusion matrix, plus which letter pairs get confused (e.g. ব/র, য/য়).
- **Expected:** about 95–98% top-1, in line with the literature. If we're below about 93%, something is wrong; fix it before moving on.
- **Output:** `train.py`, `models.py`, saved checkpoint, `results/e0.json`.

### Phase 2: Tear simulator (4–5 days, the core piece)
`tear.py`, a function `tear(img, n_pieces, seed) -> list of (fragment_img, mask, metadata)`.

How a tear is made:
1. **Tear line:** pick a random line across the image at any angle, then make it jagged with a random walk plus smoothed noise. Real paper tears wiggle, they aren't straight cuts.
2. **2, 3 or 4 pieces:** apply 1–3 tear lines. For 3 or more pieces, check that each piece is a single connected region and none is a tiny sliver (minimum area, e.g. ≥10% of the image).
3. **Edge realism (optional, toggled on/off):**
   - a thin white "fibre" fringe along the tear edge
   - a small strip of material lost along the tear (0–3 px)
   - slight per-piece rotation and offset, like pieces lying loose on a table
4. **Metadata saved per piece:** area fraction, **ink fraction** (share of the letter's dark pixels this piece holds), and which part of the letter it is (top, bottom, left, right).

**Why ink fraction matters:** a piece with 50% of the paper might hold 5% or 90% of the letter. Ink fraction is the variable that actually explains accuracy, so every result gets reported against it.

**Validation of the simulator:** look at a grid of 100 random tears, then compare side by side against 20 real torn samples from Phase 5. Adjust until they look alike.

**Fixed test benchmarks:** tear each test image with a fixed seed for 2, 3 and 4 pieces, and save the results to disk as `bench/test_{2,3,4}p/`. Every model is then scored on exactly the same fragments.

### Phase 3: Degradation and tear-aware training (E1, E2) (3–4 days)
- **E1:** run the Phase 1 model unchanged on single fragments.
  - Settings: a random piece, and the largest-ink piece, for 2, 3 and 4 pieces.
  - Plot: accuracy against ink fraction, as a curve with bins of 0–10%, 10–20%, …
- **E2:** retrain the same architecture with **on-the-fly tearing**: each batch, a random share of images (e.g. 50%) get torn and one piece is kept. Intact images stay in the mix so intact accuracy doesn't collapse.
  - Report: accuracy on intact *and* on torn pieces. A good result is a large gain on torn pieces at a small cost on intact ones.
- **Ablation:** turn the edge-realism options off one at a time, to see which ones matter.

### Phase 4: Using all the pieces (E3, E4) (1–2 weeks)
In the real use case you'd usually have all the pieces of a letter, just jumbled.

**E3: multi-fragment fusion (no reassembly).**
- A shared CNN encoder turns each piece into a feature vector. The vectors are combined with an order-free pooling (mean, max, or attention pooling), then classified.
- This is an order-free "set" model: it doesn't care what order the pieces come in or how they fit together, so no reassembly step is needed.
- Compare against simpler fusions: (a) average the per-piece predictions, (b) take the most confident piece.

**E4: reassemble, then read.**
- **E4-oracle:** put the pieces back exactly using the stored metadata, then run the E2 model. This is the upper bound, i.e. what perfect reassembly would give.
- **E4-real:** a simple reassembly. Score every pair of tear edges with a learned pairwise compatibility network (Siamese, the "find my twin" idea from Paixão and Bordeaux), then greedily join the best-matching pairs.
- Measure two things: reassembly accuracy (are the pieces put back correctly?) and the final recognition accuracy.

**Expected story:** oracle reassembly ≥ fusion ≥ best single piece ≥ random single piece. The interesting result is how close fusion gets to oracle reassembly. If it gets close, you don't need the harder reassembly step at all.

**Scope note:** E4-real is the riskiest part. If time runs short, cut it to E4-oracle only and list real reassembly as future work. E3 is the safer main contribution.

### Phase 5: Real torn-paper test set (E5) (runs in parallel from week 2)
- **Form:** one A4 sheet with a grid of 50 boxes, one per letter, each about 3×3 cm, with a small printed class number in the corner of each box.
- **Writers:** aim for 10 or more people, to get a mix of handwriting styles. Record age bracket and gender only, no names, to match BanglaLekha's metadata.
- **Process:**
  1. The writer fills the form.
  2. Cut the boxes apart.
  3. Tear each box by hand into 2, 3 or 4 pieces, roughly evenly split across the three.
  4. Photograph the pieces of each box on a plain dark background (good contrast), phone held overhead, even light.
- **Target:** 10 writers × 50 letters = 500 torn letters, about 1,500 pieces.
- **Labeling:** a file name or sheet recording `writer, class, n_pieces, photo_file`.
- **Processing pipeline (`real_prep.py`):**
  1. Segment the pieces from the background (threshold, then connected components).
  2. Crop each piece.
  3. Binarize the ink.
  4. Pad and resize to 64×64, matching the training format.
- **Also photograph each box intact before tearing.** This gives a real-world E0 number to compare against.
- **E5:** run E0, E2 and E3 (and E4 if built) on the real set, then compare with the simulated benchmark. The gap between the two numbers measures how realistic the simulator is.

### Phase 6: Generalization check (optional, 2–3 days)
- Train on BanglaLekha, then test on CMATERdb's 50 basic letters (a different lab, country and writers).
- You'd need to map CMATERdb's classes to ours by hand. Only do this if time allows.

### Phase 7: Write-up (1–2 weeks)
Sections: Intro → Related work (the 8 papers) → Dataset & tear simulator → Methods (E0–E4) → Results → Real-world test → Limitations → Future work.

---

## 4. Evaluation protocol (applies to everything)

- **Splits:** train only on `train`, tune on `val`, and score `test` and the real set **once**, at the end.
- **Metrics:** top-1 and top-5 accuracy, macro-F1 (to guard against a few classes dominating), and a confusion matrix.
- **Breakdowns:**
  - by number of pieces (2, 3, 4)
  - by ink-fraction bin
  - by which part was kept (top, bottom, left, right)
  - by letter class. Some letters differ only in a dot or a small stroke, so losing that part is fatal.
- **Seeds:** run every headline number with 3 random seeds and report mean ± std. Differences under about 1 point aren't real unless the seeds agree.
- **One results table** (`results/summary.csv`), with columns: experiment, model, seed, condition, top1, top5, macroF1.

---

## 5. Repo layout

```
letter/
  PLAN.md
  prep.py            # done: invert + writer split
  tear.py            # tear simulator
  make_bench.py      # fixed torn test sets
  data.py            # datasets / loaders (intact, torn-on-the-fly, fragment sets)
  models.py          # CNN, ResNet18-1ch, set-fusion model, pairwise matcher
  train.py           # one script, experiment chosen by config/flags
  eval.py            # all metrics + breakdowns -> results/
  real_prep.py       # photos -> 64x64 fragments
  data/  bench/  real/  runs/  results/
```

Keep it flat with no framework: plain PyTorch, plus argparse flags for each experiment.

---

## 6. Timeline (about 8–10 weeks)

| Week | Work |
|---|---|
| 1 | Phase 0 + Phase 1 (baseline done) · print forms |
| 2–3 | Phase 2 tear simulator + benchmark · start collecting real samples |
| 3–4 | Phase 3 (E1, E2) |
| 5–6 | Phase 4 (E3, then E4) |
| 6–7 | Finish real data, Phase 5 (E5) · optional Phase 6 |
| 8–10 | Write-up, figures, buffer |

---

## 7. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Air has no fan, so it slows down (thermal throttling) on runs over ~10 min | Runs take longer than timed | Keep runs short (64 px, ~30 epochs), checkpoint every epoch, run overnight on a hard surface; Colab for big sweeps |
| An op is missing on MPS, or training is slower than expected | Slow or crashing runs | `PYTORCH_ENABLE_MPS_FALLBACK=1`; device-agnostic code, so Colab is a drop-in backup |
| Simulated tears don't look like real ones | E5 gap is large, which weakens the paper | Calibrate against 20 real samples early (week 3, not week 7) |
| E4-real reassembly is too hard | Lose one experiment | Keep E4-oracle; real reassembly becomes future work |
| Writer key in filenames is imperfect | Small leak between splits | Already checked 0 overlap by key; mention in limitations |
| Too few real writers | Weak real-world claim | Recruit classmates early; even 5 writers (250 letters) is reportable |
| BanglaLekha images are already clean binarized scans, unlike phone photos | Domain gap | Binarize real photos the same way; optionally add paper texture and noise in training |

---

## 8. Decisions for you to make (please mark these up)

1. **Scope of letters:** stay at 50 basic letters for the whole project, or add digits and compound characters later? *My pick: 50 only.*
2. **Main contribution:** fusion (E3) as the headline, with reassembly (E4-real) as a stretch goal? *My pick: yes.*
3. **Input size:** 64×64 (fast, standard) or 96×96 (keeps more stroke detail on small fragments)? *My pick: 64, and try 96 once in E2.*
4. **Real data size:** is 10 writers × 50 letters realistic for you to collect?
5. **Compute:** M4 Air (decided). Is Colab or a university GPU available as a backup for the 3-seed sweeps?
6. **Venue/deadline:** thesis, course project or conference paper? This decides how much of Phases 4 and 6 to keep.
7. **CMATERdb check (Phase 6):** keep or drop?
