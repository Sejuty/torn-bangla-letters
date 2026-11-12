import os, random, collections
from PIL import Image, ImageOps
SRC = '/home/sejuty/Downloads/BanglaLekha-Isolated/Images'
DST = 'data'
random.seed(0)

# Writer proxy = every filename field except the class: district_inst_gender_age_date_formserial
files = {c: sorted(os.listdir(f'{SRC}/{c}')) for c in range(1, 51)}
writer = lambda f: f.rsplit('_', 1)[0]
writers = sorted({writer(f) for fs in files.values() for f in fs})
random.shuffle(writers)
n = len(writers)
split = {w: 'train' if i < .8*n else 'val' if i < .9*n else 'test' for i, w in enumerate(writers)}
print(n, 'writers')

counts = collections.Counter()
for c, fs in files.items():
    for f in fs:
        s = split[writer(f)]
        d = f'{DST}/{s}/{c:02d}'
        os.makedirs(d, exist_ok=True)
        ImageOps.invert(Image.open(f'{SRC}/{c}/{f}').convert('L')).save(f'{d}/{f}')
        counts[s] += 1
print(dict(counts))
