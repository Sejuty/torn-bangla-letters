"""Tear simulator (Phase 2).

tear(img, n_pieces, seed, realism) -> list of (fragment PIL 'L', mask PIL 'L', metadata dict)

Input: a dark-ink-on-white letter image (any size). The image is split by jagged tear lines into
n_pieces connected pieces, each at least `min_area` of the image. Each fragment is cropped to its
piece, outside-the-piece pixels are white, and (optionally) it is slightly rotated, like a piece
lying loose on a table. metadata['T'] is the exact 2x3 map original (x, y) -> fragment (x, y), so a
fragment can be put back in place (oracle reassembly) and reassembly guesses can be scored.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

FULL = dict(fibre=True, loss=True, rotate=True)
NONE = dict(fibre=False, loss=False, rotate=False)


def realism_from_flag(flag):
    """'full' | 'none' | 'no-fibre' | 'no-loss' | 'no-rotate'"""
    if flag == 'full':
        return dict(FULL)
    if flag == 'none':
        return dict(NONE)
    r = dict(FULL)
    r[flag.removeprefix('no-')] = False
    return r


# ---------- 2x3 affine helpers, all in (x, y) pixel coordinates ----------

def affine(A, t):
    return np.hstack([np.asarray(A, float), np.asarray(t, float).reshape(2, 1)])


def compose(M2, M1):
    """Apply M1 first, then M2."""
    return affine(M2[:, :2] @ M1[:, :2], M2[:, :2] @ M1[:, 2] + M2[:, 2])


def invert(M):
    Ai = np.linalg.inv(M[:, :2])
    return affine(Ai, -Ai @ M[:, 2])


def rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def warp(arr, M, out_hw, order, cval):
    """out[q] = arr[M^-1 q], where M maps input (x, y) -> output (x, y)."""
    Mi = invert(M)
    P = np.array([[0, 1], [1, 0]])  # (x, y) <-> (row, col)
    return ndimage.affine_transform(np.asarray(arr, np.float32), P @ Mi[:, :2] @ P, P @ Mi[:, 2],
                                    output_shape=out_hw, order=order, cval=cval)


def rotate_tight(img, mask, deg, M_in=None):
    """Rotate (img, mask) about the centre, crop tight to the rotated mask.
    img: float array, white = 255 outside the piece; mask: bool. M_in: map from some earlier frame
    into img's frame (default identity). Returns (img_r, mask_r, M) with M: earlier frame -> img_r."""
    h, w = mask.shape
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    R = rot(deg)
    W2 = int(np.ceil(abs(w * R[0, 0]) + abs(h * R[0, 1]))) + 4
    H2 = int(np.ceil(abs(w * R[1, 0]) + abs(h * R[1, 1]))) + 4
    M = affine(R, np.array([(W2 - 1) / 2, (H2 - 1) / 2]) - R @ c)
    m = warp(mask, M, (H2, W2), order=0, cval=0) > 0.5
    if deg != 0:
        m = _largest(m)  # nearest-neighbour resampling can cut 1-6 px corners off a jagged edge
    im = warp(img, M, (H2, W2), order=1, cval=255)
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    M = compose(affine(np.eye(2), [-x0, -y0]), M)
    im = np.where(m, im, 255)[y0:y1, x0:x1]
    if M_in is not None:
        M = compose(M, M_in)
    return im, m[y0:y1, x0:x1], M


# ---------- tear lines ----------

def _profile(rng, n, amp):
    """Jagged offset along a tear line: smoothed random walk (slow wiggle) + fine roughness."""
    walk = np.cumsum(rng.normal(0, 1, n))
    walk = ndimage.gaussian_filter1d(walk, sigma=8)
    walk -= np.linspace(walk[0], walk[-1], n)  # keep the tear running along its chosen direction
    walk *= amp / (np.abs(walk).max() + 1e-6)
    fine = ndimage.gaussian_filter1d(rng.normal(0, 1, n), 0.8)
    return walk + 0.7 * fine / (fine.std() + 1e-6)


def _largest(region):
    lab, k = ndimage.label(region)
    if k <= 1:
        return region
    sizes = ndimage.sum(region, lab, range(1, k + 1))
    return lab == (np.argmax(sizes) + 1)


def _split(region, rng, xx, yy, realism, max_loss, fibre_w, min_px, tries=40):
    """Split one region along a jagged line. Returns (side_a, side_b, lost, fibre_band) or None."""
    H, W = region.shape
    ys, xs = np.nonzero(region)
    D = int(np.ceil(np.hypot(H, W))) + 2
    for _ in range(tries):
        px = xs.mean() + rng.normal(0, 0.25 * xs.std())
        py = ys.mean() + rng.normal(0, 0.25 * ys.std())
        th = rng.uniform(0, np.pi)
        u = (xx - px) * np.cos(th) + (yy - py) * np.sin(th)
        v = -(xx - px) * np.sin(th) + (yy - py) * np.cos(th)
        prof = _profile(rng, 2 * D + 1, rng.uniform(0.03, 0.08) * max(H, W))
        d = v - prof[np.clip(np.round(u + D).astype(int), 0, 2 * D)]
        half = rng.uniform(0, max_loss) / 2 if realism['loss'] else 0.0
        a_raw, b_raw = region & (d > half), region & (d < -half)
        a, b = _largest(a_raw), _largest(b_raw)
        islands = (a_raw & ~a).sum() + (b_raw & ~b).sum()
        if a.sum() < min_px or b.sum() < min_px or islands > 0.02 * region.sum():
            continue
        lost = region & ~a & ~b
        band = region & (np.abs(d) >= half) & (np.abs(d) < half + fibre_w) if realism['fibre'] else np.zeros_like(region)
        return a, b, lost, band
    return None


def _part(mask, H, W):
    ys, xs = np.nonzero(mask)
    dx, dy = xs.mean() / W - 0.5, ys.mean() / H - 0.5
    if max(abs(dx), abs(dy)) < 0.12:
        return 'center'
    if abs(dy) >= abs(dx):
        return 'top' if dy < 0 else 'bottom'
    return 'left' if dx < 0 else 'right'


def tear(img, n_pieces, seed, realism=FULL, min_area=0.10, max_rot=10.0, max_loss=3.0, fibre_w=2):
    rng = np.random.default_rng(seed)
    a = np.asarray(img.convert('L'), dtype=np.float32)
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    min_px = min_area * H * W

    for _ in range(100):
        labels = np.ones((H, W), np.int16)  # piece id 1..n, 0 = paper lost along a tear
        band = np.zeros((H, W), bool)
        ok = True
        for k in range(2, n_pieces + 1):
            areas = np.array([(labels == i).sum() for i in range(1, k)], float)
            cand = [i for i in range(1, k) if areas[i - 1] >= 2 * min_px]
            if not cand:
                ok = False
                break
            w = areas[[i - 1 for i in cand]]
            i = cand[rng.choice(len(cand), p=w / w.sum())]
            res = _split(labels == i, rng, xx, yy, realism, max_loss, fibre_w, min_px)
            if res is None:
                ok = False
                break
            sa, sb, lost, b = res
            labels[sb] = k
            labels[lost] = 0
            band |= b
        if ok:
            break
    else:
        raise RuntimeError(f'could not tear into {n_pieces} pieces (seed {seed})')

    ink0 = a < 128
    total_ink = max(int(ink0.sum()), 1)
    if realism['fibre']:  # torn fibres: ink near the tear edge drops out in patches
        a = a.copy()
        a[band & ink0 & (rng.random((H, W)) < 0.5)] = 255
    ink = a < 128

    out = []
    for k in range(1, n_pieces + 1):
        m = labels == k
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        crop = np.where(m, a, 255)[y0:y1, x0:x1]
        deg = float(rng.uniform(-max_rot, max_rot)) if realism['rotate'] else 0.0
        frag, fmask, T = rotate_tight(crop, m[y0:y1, x0:x1], deg, affine(np.eye(2), [-x0, -y0]))
        meta = dict(piece=k - 1, n_pieces=n_pieces, H=H, W=W, angle=round(deg, 2),
                    area_frac=round(float(m.sum()) / (H * W), 4),
                    ink_frac=round(float((ink & m).sum()) / total_ink, 4),
                    part=_part(m, H, W), bbox=[int(x0), int(y0), int(x1), int(y1)],
                    T=np.round(T, 6).tolist(), seed=int(seed), realism=realism)
        out.append((Image.fromarray(np.clip(frag, 0, 255).astype(np.uint8)),
                    Image.fromarray((fmask * 255).astype(np.uint8)), meta))
    return out


def reassemble_oracle(frags, masks, metas):
    """Put fragments back exactly (using metadata['T']). Returns a dark-ink-on-white PIL image."""
    H, W = metas[0]['H'], metas[0]['W']
    canvas = np.full((H, W), 255, np.float32)
    for f, m, meta in zip(frags, masks, metas):
        Ti = invert(np.array(meta['T']))
        mf = warp(np.asarray(m) > 127, Ti, (H, W), order=0, cval=0) > 0.5
        ff = warp(np.asarray(f, np.float32), Ti, (H, W), order=1, cval=255)
        canvas = np.where(mf, np.minimum(canvas, ff), canvas)
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))


if __name__ == '__main__':  # self-check on a few dry images
    import glob, sys, time
    root = sys.argv[1] if len(sys.argv) > 1 else 'data_dry/test'
    files = sorted(glob.glob(f'{root}/*/*.png'))[:60]
    for name, rl in [('none', NONE), ('full', FULL)]:
        sums, ious, areas, t0, nconn = [], [], [], time.time(), 0
        for i, f in enumerate(files):
            img = Image.open(f)
            n = 2 + i % 3
            ps = tear(img, n, seed=i, realism=rl)
            sums.append(sum(p[2]['ink_frac'] for p in ps))
            areas += [p[2]['area_frac'] for p in ps]
            nconn += sum(ndimage.label(np.asarray(p[1]) > 127)[1] == 1 for p in ps)
            rec = np.asarray(reassemble_oracle(*zip(*ps))) < 128
            org = np.asarray(img.convert('L')) < 128
            ious.append((rec & org).sum() / max((rec | org).sum(), 1))
        print(f'{name:5s} ms/tear {1000*(time.time()-t0)/len(files):.1f} | ink_frac sum min {min(sums):.3f} '
              f'mean {np.mean(sums):.3f} max {max(sums):.3f} | min area {min(areas):.3f} | '
              f'connected {nconn}/{len(areas)} | oracle ink IoU mean {np.mean(ious):.3f} min {min(ious):.3f}')
