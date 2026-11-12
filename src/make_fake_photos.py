"""DRY RUN ONLY: fake 'phone photos' of torn pieces, to exercise real_prep.py before real photos exist.

Takes letters from a split, tears them with the simulator, lays the pieces on a dark, noisy, unevenly
lit background (small rotation, random spots), blurs, and saves JPEGs plus labels.csv in the format
real_prep.py expects. Results on these photos only test the photo pipeline (segmentation, binarising)
-- they say NOTHING about real torn paper, because the tears come from our own simulator.

  python src/make_fake_photos.py --data data_dry --split test --writers 2 --out real_dry/photos
"""
import argparse, csv, glob, os, zlib
import numpy as np
from PIL import Image, ImageFilter
from tear import tear


def lay_out(pieces, rng, bg_hw=(700, 900)):
    """pieces: list of (gray PIL, mask PIL). Returns an RGB photo."""
    H, W = bg_hw
    yy, xx = np.mgrid[0:H, 0:W]
    light = 0.75 + 0.25 * np.cos((xx / W - rng.uniform()) * 2) * np.cos((yy / H - rng.uniform()) * 2)
    bg = np.array([38, 42, 48], np.float32) + rng.normal(0, 6, (H, W, 3))
    photo = bg.copy()
    taken = np.zeros((H, W), bool)
    for g, m in pieces:
        deg = rng.uniform(-8, 8)
        g = g.rotate(deg, expand=True, fillcolor=255, resample=Image.BILINEAR)
        m = m.rotate(deg, expand=True, fillcolor=0)
        scale = rng.uniform(1.4, 1.8)  # phone photos are higher resolution than the dataset scans
        size = (int(g.width * scale), int(g.height * scale))
        g, m = np.asarray(g.resize(size, Image.BILINEAR), np.float32), np.asarray(m.resize(size)) > 127
        h, w = m.shape
        for _ in range(200):  # random spot that doesn't touch another piece
            y, x = rng.integers(20, H - h - 20), rng.integers(20, W - w - 20)
            if not taken[max(y - 40, 0):y + h + 40, max(x - 40, 0):x + w + 40].any():
                break
        paper = np.array([238, 233, 222], np.float32) + rng.normal(0, 4, (h, w, 3))
        ink = np.array([25, 25, 35], np.float32)
        a = (255 - g)[..., None] / 255  # 1 = ink
        rgb = paper * (1 - a) + ink * a
        region = photo[y:y + h, x:x + w]
        region[m] = rgb[m]
        taken[y:y + h, x:x + w] |= m
    photo = np.clip(photo * light[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(photo).filter(ImageFilter.GaussianBlur(0.8))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data_dry')
    p.add_argument('--split', default='test')
    p.add_argument('--writers', type=int, default=2)
    p.add_argument('--out', default='real_dry/photos')
    a = p.parse_args()
    files = sorted(glob.glob(f'{a.data}/{a.split}/*/*.png'))
    writers = sorted({os.path.basename(f).rsplit('_', 1)[0] for f in files})[:a.writers]
    os.makedirs(a.out, exist_ok=True)
    labels = []
    for wi, w in enumerate(writers):
        for f in [f for f in files if os.path.basename(f).rsplit('_', 1)[0] == w]:
            cls = int(f.split('/')[-2])
            rng = np.random.default_rng(zlib.crc32(f.encode()))
            img = Image.open(f).convert('L')
            name = f'w{wi:02d}_{cls:02d}'
            whole = Image.fromarray(np.full((img.height, img.width), 255, np.uint8))
            lay_out([(img, whole)], rng).save(f'{a.out}/{name}_intact.jpg', quality=85)
            labels.append(dict(writer=f'w{wi:02d}', **{'class': cls}, n_pieces=1, photo_file=f'{name}_intact.jpg', kind='intact'))
            n = 2 + (cls + wi) % 3  # roughly even split over 2/3/4 pieces, as in the plan
            ps = tear(img, n, int(rng.integers(2**31 - 1)))
            lay_out([(fr, m) for fr, m, _ in ps], rng).save(f'{a.out}/{name}_torn.jpg', quality=85)
            labels.append(dict(writer=f'w{wi:02d}', **{'class': cls}, n_pieces=n, photo_file=f'{name}_torn.jpg', kind='torn'))
    with open(f'{os.path.dirname(a.out.rstrip("/"))}/labels.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, ['writer', 'class', 'n_pieces', 'photo_file', 'kind'])
        wr.writeheader(); wr.writerows(labels)
    print(f'{len(labels)} fake photos from {len(writers)} writers -> {a.out}')


if __name__ == '__main__':
    main()
