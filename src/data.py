"""Datasets and loaders for intact letters.

Folders: <root>/<split>/<01..50>/*.png, dark ink on white.
Tensors handed to the model are 1 x S x S floats with ink = 1 and paper = 0
(inverted back), so padding, missing torn regions and zero-padding all read as "no ink".
"""
import random
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T


class PadSquare:
    """Pad with white to a square, centred, so the letter is not stretched."""
    def __call__(self, im):
        w, h = im.size
        s = max(w, h)
        return ImageOps.expand(im, ((s - w) // 2, (s - h) // 2, s - w - (s - w) // 2, s - h - (s - h) // 2), fill=255)


def make_transform(size=64, aug=False):
    t = [T.Grayscale(1), PadSquare(), T.Resize((size, size), antialias=True)]
    if aug:  # no flips: flipping changes Bangla letters
        t.append(T.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1), fill=255))
    t += [T.ToTensor(), invert]
    return T.Compose(t)


# Module-level functions, not lambdas: macOS DataLoader workers use spawn and must pickle these.
def invert(x):
    return 1.0 - x


def open_image(path):
    return Image.open(path)


def load_split(root, split, size=64, aug=False):
    return datasets.ImageFolder(f'{root}/{split}', transform=make_transform(size, aug), loader=open_image)


def make_loaders(root, size=64, batch=256, workers=4, aug=True, subset=None, seed=0):
    tr = load_split(root, 'train', size, aug)
    va = load_split(root, 'val', size, False)
    assert tr.classes == va.classes and len(tr.classes) == 50, tr.classes
    if subset:  # small fixed subset of train, used for the overfit test
        idx = list(range(len(tr)))
        random.Random(seed).shuffle(idx)
        tr = Subset(tr, idx[:subset])
    kw = dict(batch_size=batch, num_workers=workers, persistent_workers=workers > 0)
    return (DataLoader(tr, shuffle=True, drop_last=False, **kw),
            DataLoader(va, shuffle=False, **kw))


# ---------------- torn data (Phases 3-5) ----------------
import json
import numpy as np
from torch.utils.data import Dataset
from tear import tear, FULL


def _rng(fixed_seed, i):
    """Fixed -> same tear every time (val); otherwise driven by torch's per-worker RNG (reproducible)."""
    if fixed_seed is not None:
        return np.random.default_rng([fixed_seed, i])
    return np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))


class TornSingle(Dataset):
    """E2 training: with prob p, tear into 2-4 pieces and keep one random piece that has ink; else intact."""
    def __init__(self, root, split, size=64, aug=True, p=0.5, realism=FULL, fixed_seed=None):
        self.base = datasets.ImageFolder(f'{root}/{split}', loader=open_image)
        self.t, self.p, self.realism, self.fixed = make_transform(size, aug), p, realism, fixed_seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        rng = _rng(self.fixed, i)
        if rng.random() < self.p:
            pieces = tear(img, int(rng.integers(2, 5)), int(rng.integers(2**31 - 1)), self.realism)
            inked = [pc for pc in pieces if pc[2]['ink_frac'] > 0] or pieces
            img = inked[int(rng.integers(len(inked)))][0]
        return self.t(img), y


class TornSet(Dataset):
    """E3 training: all pieces of one letter (2-4, or the intact image with prob p_intact)."""
    def __init__(self, root, split, size=64, aug=True, p_intact=0.1, realism=FULL, fixed_seed=None):
        self.base = datasets.ImageFolder(f'{root}/{split}', loader=open_image)
        self.t, self.p_intact, self.realism, self.fixed = make_transform(size, aug), p_intact, realism, fixed_seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        rng = _rng(self.fixed, i)
        if rng.random() < self.p_intact:
            ims = [img]
        else:
            ims = [pc[0] for pc in tear(img, int(rng.integers(2, 5)), int(rng.integers(2**31 - 1)), self.realism)]
        order = rng.permutation(len(ims))  # pieces come in no particular order
        return torch.stack([self.t(ims[k]) for k in order]), y


def collate_sets(batch):
    """Pad sets to the largest piece count in the batch. Returns x (B,K,1,S,S), mask (B,K), y (B)."""
    K = max(len(xs) for xs, _ in batch)
    B, S = len(batch), batch[0][0].shape[-1]
    x = torch.zeros(B, K, 1, S, S)
    mask = torch.zeros(B, K, dtype=torch.bool)
    for b, (xs, _) in enumerate(batch):
        x[b, :len(xs)] = xs
        mask[b, :len(xs)] = True
    return x, mask, torch.tensor([y for _, y in batch])


def read_bench(bench_dir):
    with open(f'{bench_dir}/meta.jsonl') as f:
        return [json.loads(l) for l in f]


class BenchPieces(Dataset):
    """Fixed benchmark, one item per fragment. Works for simulated (make_bench) and real (real_prep) sets."""
    def __init__(self, bench_dir, size=64):
        self.dir, self.rows, self.t = bench_dir, read_bench(bench_dir), make_transform(size, False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.t(Image.open(f'{self.dir}/{r["frag"]}')), r['label'], i


def group_letters(rows):
    """Bench rows -> {letter id: [row indices in piece order]}, preserving first-seen letter order."""
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(r['letter'], []).append(i)
    return groups


class BenchSets(Dataset):
    """Fixed benchmark, one item per letter: all its fragments (for set models, E3)."""
    def __init__(self, bench_dir, size=64):
        self.pieces = BenchPieces(bench_dir, size)
        self.letters = list(group_letters(self.pieces.rows).values())

    def __len__(self):
        return len(self.letters)

    def __getitem__(self, i):
        idx = self.letters[i]
        return torch.stack([self.pieces[j][0] for j in idx]), self.pieces.rows[idx[0]]['label']


if __name__ == '__main__':  # smoke test: python src/data.py data_dry
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else 'data_dry'
    tl, vl = make_loaders(root, batch=256, workers=0)
    x, y = next(iter(tl))
    print('train', len(tl.dataset), 'val', len(vl.dataset))
    print('batch', tuple(x.shape), x.dtype, 'range', x.min().item(), x.max().item(),
          'ink frac', round(x.mean().item(), 3), 'labels', y.min().item(), '-', y.max().item())
