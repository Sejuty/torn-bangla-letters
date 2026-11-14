"""E4-real: put jumbled torn pieces back together without knowing how they fit.

Greedy geometric matcher (no learning yet):
  1. Start from the largest piece.
  2. For every remaining piece and every small rotation, slide it around the current assembly (FFT
     correlation) and score each spot:  contact with the assembly's edge  -  3 x overlap.
  3. Re-rank the best spots by how compact the result is (convex-hull deficit): a correct fit makes
     the paper rectangle whole again; gluing pieces along straight outer edges doesn't.
  4. Place the winner, repeat until every piece is placed.

The plan's learned pairwise matcher (Siamese "find my twin" network) would replace the hand-made
score in step 2/3; this module is the baseline and the plumbing it plugs into.
"""
import numpy as np
from PIL import Image
from scipy import ndimage, signal
from scipy.spatial import ConvexHull, QhullError
from tear import rotate_tight, affine, compose, invert


def _hull_deficit(mask):
    edge = mask & ~ndimage.binary_erosion(mask)
    ys, xs = np.nonzero(edge)
    if len(xs) < 3:
        return 0.0
    try:
        return max(ConvexHull(np.c_[xs, ys]).volume - mask.sum(), 0.0)
    except QhullError:
        return 0.0


def assemble(frags, masks, rot_grid=tuple(range(-20, 21, 2)), ring=4, tol=2, w_overlap=3.0, w_hull=0.5, topk=6):
    """frags: list of float arrays (white = 255 off-piece); masks: list of bool arrays (same shapes).
    Returns (PIL image cropped to the assembly, {piece index: 2x3 map piece frame -> canvas}, anchor index)."""
    n = len(frags)
    S = int(sum(np.hypot(*m.shape) for m in masks) * 2) + 16
    cm = np.zeros((S, S), bool)
    ci = np.full((S, S), 255, np.float32)

    def paste(img, m, ty, tx):
        h, w = m.shape
        cm[ty:ty + h, tx:tx + w] |= m
        ci[ty:ty + h, tx:tx + w] = np.where(m, np.minimum(ci[ty:ty + h, tx:tx + w], img), ci[ty:ty + h, tx:tx + w])

    a = int(np.argmax([m.sum() for m in masks]))
    h, w = masks[a].shape
    oy, ox = (S - h) // 2, (S - w) // 2
    paste(frags[a], masks[a], oy, ox)
    maps = {a: affine(np.eye(2), [ox, oy])}
    left = [k for k in range(n) if k != a]
    rots = {k: [(d, *rotate_tight(frags[k], masks[k], d)) for d in rot_grid] for k in left}
    margin = int(max(max(m.shape) for m in masks) * 1.5) + ring + 2

    while left:
        ys, xs = np.nonzero(cm)  # search window around the current assembly
        y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin, S)
        x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin, S)
        win = cm[y0:y1, x0:x1]
        # Tolerance: a true fit is off by ~1-2 px along the seam (rotation grid, pixel rounding), so overlap
        # only counts against the assembly's core, and contact is a band from -tol to +ring around its edge.
        core = ndimage.binary_erosion(win, iterations=tol)
        ringm = (ndimage.binary_dilation(win, iterations=ring) & ~core).astype(np.float32)
        winf = core.astype(np.float32)
        cands = []
        for k in left:
            for d, im, m, M in rots[k]:
                mf = m[::-1, ::-1].astype(np.float32)
                score = signal.fftconvolve(ringm, mf, mode='valid') - w_overlap * signal.fftconvolve(winf, mf, mode='valid')
                for f in np.argpartition(score.ravel(), -topk)[-topk:]:
                    ty, tx = np.unravel_index(f, score.shape)
                    cands.append((score[ty, tx], k, ty + y0, tx + x0, im, m, M))
        cands.sort(key=lambda c: -c[0])
        best = None
        for sc, k, ty, tx, im, m, M in cands[:topk * 4]:
            u = cm.copy()
            u[ty:ty + m.shape[0], tx:tx + m.shape[1]] |= m
            final = sc - w_hull * _hull_deficit(u[y0:y1, x0:x1])
            if best is None or final > best[0]:
                best = (final, k, ty, tx, im, m, M)
        _, k, ty, tx, im, m, M = best
        paste(im, m, ty, tx)
        maps[k] = compose(affine(np.eye(2), [tx, ty]), M)
        left.remove(k)

    ys, xs = np.nonzero(cm)
    out = ci[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), maps, a


def placement_errors(maps, anchor, metas, masks):
    """Compare guessed placements with the truth (simulated pieces only).
    For each non-anchor piece: angle error (deg) and position error (px) of its centre, both measured
    relative to the anchor piece. Returns list of (angle_err, pos_err)."""
    to_anchor_frame = invert(maps[anchor])
    Ta = np.array(metas[anchor]['T'])
    errs = []
    for k, Mk in maps.items():
        if k == anchor:
            continue
        guess = compose(to_anchor_frame, Mk)                      # piece k frame -> anchor frame (estimated)
        truth = compose(Ta, invert(np.array(metas[k]['T'])))      # piece k frame -> anchor frame (true)
        ang = np.degrees(np.arctan2(guess[1, 0], guess[0, 0]) - np.arctan2(truth[1, 0], truth[0, 0]))
        ang = (ang + 180) % 360 - 180
        ys, xs = np.nonzero(masks[k])
        c = np.array([xs.mean(), ys.mean(), 1.0])
        errs.append((abs(ang), float(np.linalg.norm(guess @ c - truth @ c))))
    return errs
