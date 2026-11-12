import os, random, collections, argparse
from PIL import Image, ImageOps

p = argparse.ArgumentParser(description='Invert BanglaLekha letters 1-50 and split 80/10/10 by writer.')
p.add_argument('--src', default=os.path.expanduser('~/Downloads/BanglaLekha-Isolated/Images'))
p.add_argument('--dst', default='data')
p.add_argument('--writers-per-split', default=None,
               help='e.g. 32,4,4: keep only the first N train/val/test writers (dry-run slice)')
args = p.parse_args()
SRC, DST = args.src, args.dst
random.seed(0)

# Writer proxy = every filename field except the class: district_inst_gender_age_date_formserial
files = {c: sorted(os.listdir(f'{SRC}/{c}')) for c in range(1, 51)}
writer = lambda f: f.rsplit('_', 1)[0]
writers = sorted({writer(f) for fs in files.values() for f in fs})
random.shuffle(writers)
n = len(writers)
split = {w: 'train' if i < .8*n else 'val' if i < .9*n else 'test' for i, w in enumerate(writers)}
print(n, 'writers')

# Slice: the split is computed on all writers first, so each kept writer stays in its real split.
if args.writers_per_split:
    quota = dict(zip(['train', 'val', 'test'], map(int, args.writers_per_split.split(','))))
    keep, taken = set(), collections.Counter()
    for w in writers:
        s = split[w]
        if taken[s] < quota[s]:
            keep.add(w)
            taken[s] += 1
    split = {w: s for w, s in split.items() if w in keep}
    print('slice writers:', dict(taken))

counts = collections.Counter()
seen = collections.defaultdict(set)
for c, fs in files.items():
    for f in fs:
        w = writer(f)
        if w not in split:
            continue
        s = split[w]
        seen[s].add(w)
        d = f'{DST}/{s}/{c:02d}'
        os.makedirs(d, exist_ok=True)
        ImageOps.invert(Image.open(f'{SRC}/{c}/{f}').convert('L')).save(f'{d}/{f}')
        counts[s] += 1
print(dict(counts))
overlap = (seen['train'] & seen['val']) | (seen['train'] & seen['test']) | (seen['val'] & seen['test'])
print('writer overlap:', len(overlap))
