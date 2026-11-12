# Torn Bangla Letters

Recognizing handwritten Bangla characters from torn paper fragments.

Uses the 50 basic letters of [BanglaLekha-Isolated](https://data.mendeley.com/datasets/hf6sf8zrkc/2). The dataset is not included in this repo; download it, then run:

```bash
python3 prep.py   # edit SRC inside to point at BanglaLekha-Isolated/Images
```

This inverts the images to dark ink on white and splits them 80/10/10 into `data/{train,val,test}` by writer, so no writer appears in two splits.

See [PLAN.md](PLAN.md) for the full research plan.
