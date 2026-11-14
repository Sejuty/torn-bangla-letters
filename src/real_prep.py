"""Phase 5: phone photos of torn pieces -> the same benchmark format as make_bench.py.

  python src/real_prep.py --photos real/photos --labels real/labels.csv --out real/bench

labels.csv columns: writer, class (1-50), n_pieces, photo_file, kind ('torn' or 'intact')
Photos: pieces on a plain dark background, phone held overhead, pieces roughly upright.
Output:
  <out>/real_{n}p/{frags,masks}/<cls>/<writer>_<cls>_p<k>.png + meta.jsonl   (torn; works with eval.py pieces/fusion/reassemble)
  <out>/intact/<cls>/<writer>_<cls>.png                                       (intact boxes; works with eval.py intact --data <out> --split intact)
"""
import argparse, csv, json, os
from collections import Counter
import numpy as np
from PIL import Image
from scipy import ndimage


def otsu(values):
    hist, edges = np.histogram(values, 256, (0, 256))
    p = hist / max(hist.sum(), 1)
    w0 = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); mt = mu[-1]
    between = (mt * w0 - mu) ** 2 / np.maximum(w0 * (1 - w0), 1e-12)
    return float(np.argmax(between))


def segment(photo, min_frac=0.002, stroke=14):
    """Paper is bright, background dark: threshold, clean up, one connected component per piece.
    Ink is dark like the background, so a stroke running off a torn edge cuts the paper apart; closing
    with about a stroke width re-joins it. Pieces must lie > 2*stroke px apart in the photo."""
    g = np.asarray(photo.convert('L'), np.float32)
    g = ndimage.gaussian_filter(g, 1.0)
    paper = g > otsu(g)
    paper = ndimage.binary_opening(paper, iterations=2)
    paper = ndimage.binary_closing(np.pad(paper, stroke), iterations=stroke)[stroke:-stroke, stroke:-stroke]
    paper = ndimage.binary_fill_holes(paper)  # ink strokes inside a piece are dark too: fill them back in
    lab, k = ndimage.label(paper)
    sizes = ndimage.sum(paper, lab, range(1, k + 1))
    keep = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= min_frac * paper.size]
    return [lab == i for i in keep]


def piece_to_fragment(photo, mask):
    """Crop one piece; binarise its ink against its own paper; white outside the piece."""
    g = np.asarray(photo.convert('L'), np.float32)
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = ndimage.binary_erosion(mask[y0:y1, x0:x1], iterations=2)  # drop the dark rim where paper meets background
    gc = g[y0:y1, x0:x1]
    paper_level = np.median(gc[m])
    thr = min(otsu(gc[m]), paper_level - 40)  # no ink on a piece: Otsu alone would split paper noise
    ink = m & (gc < thr)
    frag = np.where(ink, 0, 255).astype(np.uint8)
    return Image.fromarray(frag), Image.fromarray((m * 255).astype(np.uint8)), int(ink.sum()), int(m.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--photos', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    rows = list(csv.DictReader(open(a.labels)))
    metas, problems, stats = {}, [], Counter()
    for r in rows:
        cls, n, w = int(r['class']), int(r['n_pieces']), r['writer']
        photo = Image.open(f'{a.photos}/{r["photo_file"]}')
        pieces = segment(photo)
        if r['kind'] == 'intact':
            if len(pieces) != 1:
                problems.append(f'{r["photo_file"]}: expected 1 piece, found {len(pieces)}')
            frag, _, _, _ = piece_to_fragment(photo, pieces[0])
            os.makedirs(f'{a.out}/intact/{cls:02d}', exist_ok=True)
            frag.save(f'{a.out}/intact/{cls:02d}/{w}_{cls:02d}.png')
            stats['intact'] += 1
            continue
        if len(pieces) != n:
            problems.append(f'{r["photo_file"]}: label says {n} pieces, found {len(pieces)}')
            stats['count_mismatch'] += 1
            pieces = pieces[:n]
        d = f'{a.out}/real_{n}p'
        out = [piece_to_fragment(photo, m) for m in pieces]
        total_ink = max(sum(o[2] for o in out), 1)
        total_area = sum(o[3] for o in out)
        for k, (frag, mask, ink, area) in enumerate(out):
            rel = f'{cls:02d}/{w}_{cls:02d}_p{k}.png'
            for kind, im in [('frags', frag), ('masks', mask)]:
                os.makedirs(f'{d}/{kind}/{cls:02d}', exist_ok=True)
                im.save(f'{d}/{kind}/{rel}')
            metas.setdefault(d, []).append(dict(
                letter=f'{w}/{cls:02d}', label=cls - 1, writer=w, photo=r['photo_file'], frag=f'frags/{rel}', mask=f'masks/{rel}',
                piece=k, n_pieces=n, ink_frac=round(ink / total_ink, 4), area_frac=round(area / total_area, 4), part='unknown'))
        stats[f'torn_{n}p'] += 1
    for d, ms in metas.items():
        with open(f'{d}/meta.jsonl', 'w') as f:
            f.writelines(json.dumps(m) + '\n' for m in ms)
    print(dict(stats))
    print(f'{len(problems)} problem photos' + (':' if problems else ''))
    for q in problems[:20]:
        print('  ', q)


if __name__ == '__main__':
    main()
