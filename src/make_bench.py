"""Fixed torn benchmarks (Phase 2): every model is scored on exactly the same fragments.

  python src/make_bench.py --data data_dry --split test --out bench_dry
  -> bench_dry/test_{2,3,4}p/{frags,masks}/<cls>/<stem>_p<k>.png + meta.jsonl (paths relative to that folder)
  python src/make_bench.py --data data_dry --grid results/dry   # 100-tear visual check grids
"""
import argparse, glob, json, os, zlib
import numpy as np
from PIL import Image, ImageDraw
from tear import tear, realism_from_flag, reassemble_oracle, invert, warp


def letter_seed(fname, n, base):
    return (zlib.crc32(fname.encode()) + 7919 * n + 104729 * base) & 0x7fffffff


def build(data, split, out, pieces, realism, base_seed):
    files = sorted(glob.glob(f'{data}/{split}/*/*.png'))
    for n in pieces:
        d = f'{out}/{split}_{n}p'
        rows = []
        for f in files:
            cls, fname = f.split('/')[-2], os.path.basename(f)
            stem = fname[:-4]
            for frag, mask, m in tear(Image.open(f), n, letter_seed(fname, n, base_seed), realism):
                rel = f'{cls}/{stem}_p{m["piece"]}.png'
                for kind, im in [('frags', frag), ('masks', mask)]:
                    os.makedirs(f'{d}/{kind}/{cls}', exist_ok=True)
                    im.save(f'{d}/{kind}/{rel}')
                rows.append(dict(letter=f'{cls}/{stem}', label=int(cls) - 1, src=f,
                                 frag=f'frags/{rel}', mask=f'masks/{rel}', **m))
        with open(f'{d}/meta.jsonl', 'w') as fh:
            fh.writelines(json.dumps(r) + '\n' for r in rows)
        inks = np.array([r['ink_frac'] for r in rows])
        sums = {}
        for r in rows:
            sums[r['letter']] = sums.get(r['letter'], 0) + r['ink_frac']
        print(f'{d}: {len(files)} letters, {len(rows)} pieces | blank pieces (ink<2%) {np.mean(inks < .02):.1%} '
              f'| ink_frac per piece median {np.median(inks):.2f} | ink kept per letter mean {np.mean(list(sums.values())):.3f}')


COLORS = [(255, 205, 205), (200, 225, 255), (205, 245, 205), (255, 240, 190)]


def grids(data, outdir, realism, k=100):
    """Grid 1: where the tears run (pieces tinted, lost strip red). Grid 2: fragments as the model sees them."""
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(f'{data}/test/*/*.png'))
    pick = rng.choice(len(files), k, replace=False)
    os.makedirs(outdir, exist_ok=True)
    T = 96
    g1 = Image.new('RGB', (10 * T, (k // 10) * T), 'white')
    g2 = Image.new('L', (2 * 5 * T + T // 2, 10 * T), 128)  # 20 letters: 2 columns x 10 rows of [original + pieces]
    for j, i in enumerate(pick):
        img = Image.open(files[i]).convert('L')
        n = 2 + j % 3
        ps = tear(img, n, seed=j, realism=realism)
        H, W = ps[0][2]['H'], ps[0][2]['W']
        a = np.asarray(img, np.float32)
        rgb = np.zeros((H, W, 3), np.float32) + [230, 30, 30]  # red = lost along tear
        for (f, m, meta), col in zip(ps, COLORS):
            mm = warp(np.asarray(m) > 127, invert(np.array(meta['T'])), (H, W), 0, 0) > .5
            rgb[mm] = col
        rgb[a < 128] = 0
        tile = Image.fromarray(rgb.astype(np.uint8))
        tile.thumbnail((T - 4, T - 4))
        g1.paste(tile, ((j % 10) * T + 2, (j // 10) * T + 2))
        if j < 20:  # fragment row: original + each piece, as fed to the model (before 64x64 resize)
            x0, y0 = (j % 2) * (5 * T + T // 2), (j // 2) * T
            for c, im in enumerate([img] + [p[0] for p in ps]):
                im = im.copy(); im.thumbnail((T - 8, T - 8))
                g2.paste(im, (x0 + c * T + 4, y0 + 4))
    g1.save(f'{outdir}/tear_grid_map.png')
    g2.save(f'{outdir}/tear_grid_frags.png')
    print('wrote', f'{outdir}/tear_grid_map.png', f'{outdir}/tear_grid_frags.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--split', default='test')
    p.add_argument('--out', default='bench')
    p.add_argument('--pieces', type=int, nargs='+', default=[2, 3, 4])
    p.add_argument('--realism', default='full')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--grid', default=None, help='write visual check grids to this folder instead')
    a = p.parse_args()
    if a.grid:
        grids(a.data, a.grid, realism_from_flag(a.realism))
    else:
        build(a.data, a.split, a.out, a.pieces, realism_from_flag(a.realism), a.seed)
