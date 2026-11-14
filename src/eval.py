"""All evaluations. Each writes <outdir>/<name>.json (+ figures) and appends rows to <outdir>/summary.csv
(columns from PLAN.md section 4: experiment, model, seed, condition, top1, top5, macroF1, plus n and ckpt).

  intact      E0 / any model on whole letters      python src/eval.py intact --ckpt C --data data_dry --split test
  pieces      E1 / E2 single fragments             python src/eval.py pieces --ckpt C --bench bench_dry --split test
  fusion      E3 all fragments of a letter         python src/eval.py fusion --ckpt E2 --set-ckpts S1 S2 --bench ...
  reassemble  E4 oracle / real reassembly          python src/eval.py reassemble --ckpt E2 --how oracle real --bench ...
"""
import argparse, csv, json, os, zlib
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader
from data import load_split, BenchPieces, BenchSets, collate_sets, make_transform, read_bench, group_letters
from models import build, pick_device, SetFusion

# Folder 01..50 -> letter (checked by eye against one sample per class, 2026-11-12)
LETTERS = list('অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ') + ['ড়', 'ঢ়', 'য়', 'ৎ', 'ং', 'ঃ', 'ঁ']
assert len(LETTERS) == 50
SUMMARY_COLS = ['experiment', 'model', 'seed', 'condition', 'top1', 'top5', 'macroF1', 'n', 'ckpt']


# ---------------- shared helpers ----------------

def load_single(path, dev):
    ck = torch.load(path, map_location=dev)
    m = build(ck['args']['model']).to(dev)
    m.load_state_dict(ck['model']); m.eval()
    return m, ck


def load_set(path, dev):
    ck = torch.load(path, map_location=dev)
    m = SetFusion(ck['args']['model'], ck['args']['pool']).to(dev)
    m.load_state_dict(ck['model']); m.eval()
    return m, ck


@torch.no_grad()
def logits_of(model, loader, dev):
    out, ys = [], []
    for batch in loader:
        if len(batch) == 3 and batch[1].dtype == torch.bool:  # set batch (x, mask, y)
            x, m, y = batch
            out.append(model(x.to(dev), m.to(dev)).float().cpu())
        else:
            x, y = batch[0], batch[1]
            out.append(model(x.to(dev)).float().cpu())
        ys.append(torch.as_tensor(y))
    return torch.cat(out), torch.cat(ys).numpy()


@torch.no_grad()
def logits_of_images(model, images, size, dev, batch=256):
    t = make_transform(size, False)
    out = []
    for i in range(0, len(images), batch):
        out.append(model(torch.stack([t(im) for im in images[i:i + batch]]).to(dev)).float().cpu())
    return torch.cat(out)


def scores(logits, y):
    y = np.asarray(y)
    t5 = logits.topk(5, 1).indices.numpy()
    pred = t5[:, 0]
    return dict(top1=float((pred == y).mean()), top5=float((t5 == y[:, None]).any(1).mean()),
                macroF1=float(f1_score(y, pred, average='macro', labels=range(50), zero_division=0)), n=int(len(y)))


def append_summary(outdir, rows):
    """Add rows; a re-run replaces earlier rows with the same experiment/model/seed/condition/ckpt."""
    path = f'{outdir}/summary.csv'
    old = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    key = lambda r: (r['experiment'], r['model'], str(r['seed']), r['condition'], r['ckpt'])
    new_keys = {key({k: str(v) for k, v in r.items()}) for r in rows}
    keep = [r for r in old if key(r) not in new_keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, SUMMARY_COLS)
        w.writeheader()
        w.writerows(keep)
        for r in rows:
            w.writerow({k: (round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in SUMMARY_COLS})


def row(a, ck, condition, s, experiment=None):
    return dict(experiment=experiment or a.experiment, model=ck['args']['model'], seed=ck['args']['seed'],
                condition=condition, ckpt=a.ckpt if hasattr(a, 'ckpt') else '', **s)


def save_json(outdir, name, obj):
    with open(f'{outdir}/{name}.json', 'w') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    return p


# ---------------- intact (E0) ----------------

def cmd_intact(a, dev):
    model, ck = load_single(a.ckpt, dev)
    ds = load_split(a.data, a.split, ck['args']['size'], aug=False)
    logits, y = logits_of(model, DataLoader(ds, batch_size=256, num_workers=a.workers), dev)
    s = scores(logits, y)
    pred = logits.argmax(1).numpy()
    cm = confusion_matrix(y, pred, labels=range(50))
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = [dict(true=f'{i+1:02d} {LETTERS[i]}', pred=f'{j+1:02d} {LETTERS[j]}', count=int(off[i, j]))
             for i, j in zip(*np.unravel_index(np.argsort(off, axis=None)[::-1][:10], off.shape)) if off[i, j] > 0]
    save_json(a.outdir, a.name, dict(ckpt=a.ckpt, data=a.data, split=a.split, trained_epochs=int(ck['epoch']) + 1, **s,
                                     per_class_acc={f'{i+1:02d} {LETTERS[i]}': float(cm[i, i] / max(cm[i].sum(), 1)) for i in range(50)},
                                     top_confusions=pairs))
    p = plt(); fig, ax = p.subplots(figsize=(9, 8))
    im = ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap='Blues', vmin=0, vmax=1)
    ticks = range(0, 50, 5)
    ax.set_xticks(ticks, [f'{t+1:02d}' for t in ticks]); ax.set_yticks(ticks, [f'{t+1:02d}' for t in ticks])
    ax.set_xlabel('predicted class'); ax.set_ylabel('true class')
    ax.set_title(f'{a.name}: top-1 {s["top1"]:.3f} (n={s["n"]}, row-normalised)')
    fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(f'{a.outdir}/{a.name}_confusion.png', dpi=120)
    append_summary(a.outdir, [row(a, ck, f'intact_{a.split}', s)])
    print(f'{a.name}: top1={s["top1"]:.4f} top5={s["top5"]:.4f} macroF1={s["macroF1"]:.4f} n={s["n"]}')
    for q in pairs[:5]:
        print('  ', q['true'], '->', q['pred'], q['count'])


# ---------------- single pieces (E1 / E2) ----------------

BINS = np.linspace(0, 1, 11)


def cmd_pieces(a, dev):
    model, ck = load_single(a.ckpt, dev)
    out, summ = dict(ckpt=a.ckpt, bench=a.bench, split=a.split), []
    pooled = defaultdict(lambda: [0, 0])  # (key) -> [correct, total]
    curves = {}
    for n in a.pieces:
        d = f'{a.bench}/{a.split}_{n}p'
        ds = BenchPieces(d, ck['args']['size'])
        logits, y = logits_of(model, DataLoader(ds, batch_size=256, num_workers=a.workers), dev)
        rows, pred = ds.rows, logits.argmax(1).numpy()
        hit = pred == y
        groups = list(group_letters(rows).values())
        pick_random = [idx[zlib.crc32(rows[idx[0]]['letter'].encode()) % len(idx)] for idx in groups]
        pick_ink = [max(idx, key=lambda i: rows[i]['ink_frac']) for idx in groups]
        for cond, sel in [('random', pick_random), ('maxink', pick_ink), ('allpieces', list(range(len(rows))))]:
            s = scores(logits[sel], y[sel])
            out[f'{n}p_{cond}'] = s
            summ.append(row(a, ck, f'{n}p_{cond}', s))
        curve = []
        ink = np.array([r['ink_frac'] for r in rows])
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            sel = (ink >= lo) & ((ink < hi) if hi < 1 else (ink <= hi))
            curve.append(dict(bin=f'{lo:.1f}-{hi:.1f}', n=int(sel.sum()), acc=float(hit[sel].mean()) if sel.any() else None))
            pooled[('ink', f'{lo:.1f}-{hi:.1f}')][0] += int(hit[sel].sum()); pooled[('ink', f'{lo:.1f}-{hi:.1f}')][1] += int(sel.sum())
        curves[n] = curve
        for r, h in zip(rows, hit):
            for key in [('part', r['part']), ('class', f'{r["label"]+1:02d} {LETTERS[r["label"]]}')]:
                pooled[key][0] += int(h); pooled[key][1] += 1
    out['acc_by_ink_bin'] = curves
    out['acc_by_part'] = {k[1]: dict(acc=c / t, n=t) for k, (c, t) in pooled.items() if k[0] == 'part'}
    by_class = {k[1]: c / t for k, (c, t) in pooled.items() if k[0] == 'class'}
    out['worst_classes_all_pieces'] = dict(sorted(by_class.items(), key=lambda kv: kv[1])[:10])
    save_json(a.outdir, a.name, out)
    append_summary(a.outdir, summ)

    p = plt(); fig, ax = p.subplots(figsize=(7, 4.5))
    mids = (BINS[:-1] + BINS[1:]) / 2 * 100
    for n, c in curves.items():
        ax.plot(mids, [b['acc'] if b['acc'] is not None and b['n'] >= 5 else np.nan for b in c], marker='o', label=f'{n} pieces')
    ax.set_xlabel('ink fraction of the piece (%)'); ax.set_ylabel('top-1 accuracy'); ax.set_ylim(0, 1)
    ax.set_title(f'{a.name}: accuracy vs ink fraction (bins with n<5 hidden)'); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f'{a.outdir}/{a.name}_ink_curve.png', dpi=120)
    print(f'{a.name}:')
    for n in a.pieces:
        print(f'  {n}p  random {out[f"{n}p_random"]["top1"]:.3f} | max-ink {out[f"{n}p_maxink"]["top1"]:.3f} | all pieces {out[f"{n}p_allpieces"]["top1"]:.3f}')
    print('  by part:', {k: round(v['acc'], 3) for k, v in out['acc_by_part'].items()})


# ---------------- fusion (E3) ----------------

def cmd_fusion(a, dev):
    model, ck = load_single(a.ckpt, dev)
    sets = [load_set(p, dev) + (p,) for p in a.set_ckpts]
    out, summ = dict(ckpt=a.ckpt, set_ckpts=a.set_ckpts, bench=a.bench, split=a.split), []
    for n in a.pieces:
        d = f'{a.bench}/{a.split}_{n}p'
        ds = BenchPieces(d, ck['args']['size'])
        logits, y = logits_of(model, DataLoader(ds, batch_size=256, num_workers=a.workers), dev)
        groups = list(group_letters(ds.rows).values())
        yl = np.array([y[idx[0]] for idx in groups])
        prob = logits.softmax(1)
        avg = torch.stack([prob[idx].mean(0) for idx in groups]).log()
        conf = torch.stack([logits[idx[int(prob[idx].max(1).values.argmax())]] for idx in groups])
        for cond, lg in [('avg_probs', avg), ('most_confident', conf)]:
            s = scores(lg, yl); out[f'{n}p_{cond}'] = s; summ.append(row(a, ck, f'{n}p_{cond}', s))
        bs = BenchSets(d, ck['args']['size'])
        for sm, sck, path in sets:
            lg, ys = logits_of(sm, DataLoader(bs, batch_size=64, num_workers=a.workers, collate_fn=collate_sets), dev)
            assert (ys == yl).all()
            cond = f'{n}p_set_{sck["args"]["pool"]}'
            s = scores(lg, ys); out[cond] = s
            summ.append(dict(experiment=a.experiment, model=sck['args']['model'], seed=sck['args']['seed'],
                             condition=cond, ckpt=path, **s))
    save_json(a.outdir, a.name, out)
    append_summary(a.outdir, summ)
    print(f'{a.name}:')
    for n in a.pieces:
        print(f'  {n}p  ' + ' | '.join(f'{k.split("p_", 1)[1]} {v["top1"]:.3f}' for k, v in out.items() if k.startswith(f'{n}p_')))


# ---------------- reassembly (E4) ----------------

def cmd_reassemble(a, dev):
    from tear import reassemble_oracle
    from reassemble import assemble, placement_errors
    model, ck = load_single(a.ckpt, dev)
    out, summ = dict(ckpt=a.ckpt, bench=a.bench, split=a.split), []
    examples = []
    for n in a.pieces:
        d = f'{a.bench}/{a.split}_{n}p'
        rows = read_bench(d)
        groups = list(group_letters(rows).values())
        if a.limit:  # random letters (fixed seed); the bench is sorted by class, so the first N would be 1-2 classes
            pick = np.random.default_rng(0).permutation(len(groups))[:a.limit]
            groups = [groups[i] for i in sorted(pick)]
        yl = np.array([rows[idx[0]]['label'] for idx in groups])
        for how in a.how:
            imgs, ok, perrs = [], [], []
            for idx in groups:
                rs = [rows[i] for i in idx]
                fr = [Image.open(f'{d}/{r["frag"]}') for r in rs]
                ms = [Image.open(f'{d}/{r["mask"]}') for r in rs]
                if how == 'intact':  # same letters, untorn: the ceiling for this model
                    imgs.append(Image.open(rs[0]['src']))
                elif how == 'oracle':
                    imgs.append(reassemble_oracle(fr, ms, rs))
                else:
                    fa = [np.asarray(f, np.float32) for f in fr]
                    ma = [np.asarray(m) > 127 for m in ms]
                    im, maps, anchor = assemble(fa, ma)
                    imgs.append(im)
                    if 'T' in rs[0]:
                        e = placement_errors(maps, anchor, rs, ma)
                        ok.append(all(ae <= 4 and pe <= 5 for ae, pe in e)); perrs += [pe for _, pe in e]
                if len(examples) < 24 and how == 'real':
                    examples.append((n, imgs[-1]))
            lg = logits_of_images(model, imgs, ck['args']['size'], dev)
            s = scores(lg, yl)
            cond = f'{n}p_{how}'
            if ok:
                s['reassembly_acc'] = float(np.mean(ok))
                s['median_piece_pos_err_px'] = float(np.median(perrs))
                hit = lg.argmax(1).numpy() == yl
                s['top1_when_reassembled_right'] = float(hit[np.array(ok)].mean()) if any(ok) else None
                s['top1_when_reassembled_wrong'] = float(hit[~np.array(ok)].mean()) if not all(ok) else None
            out[cond] = s
            summ.append(row(a, ck, cond, {k: s[k] for k in ['top1', 'top5', 'macroF1', 'n']}))
            extra = f' | reassembled right {s["reassembly_acc"]:.3f}' if 'reassembly_acc' in s else ''
            print(f'  {cond:14s} top1 {s["top1"]:.3f}{extra}', flush=True)
    save_json(a.outdir, a.name, out)
    append_summary(a.outdir, summ)
    if examples:  # look at some real reassemblies
        T = 110
        g = Image.new('L', (8 * T, 3 * T), 128)
        for j, (n, im) in enumerate(examples):
            im = im.copy(); im.thumbnail((T - 6, T - 6)); g.paste(im, ((j % 8) * T + 3, (j // 8) * T + 3))
        g.save(f'{a.outdir}/{a.name}_examples.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ['intact', 'pieces', 'fusion', 'reassemble']:
        s = sub.add_parser(name)
        s.add_argument('--ckpt', required=True)
        s.add_argument('--name', required=True)
        s.add_argument('--experiment', required=True, help='label for summary.csv, e.g. E1')
        s.add_argument('--outdir', default='results')
        s.add_argument('--split', default='test')
        s.add_argument('--workers', type=int, default=4)
        if name == 'intact':
            s.add_argument('--data', default='data')
        else:
            s.add_argument('--bench', default='bench')
            s.add_argument('--pieces', type=int, nargs='+', default=[2, 3, 4])
        if name == 'fusion':
            s.add_argument('--set-ckpts', nargs='*', default=[])
        if name == 'reassemble':
            s.add_argument('--how', nargs='+', default=['intact', 'oracle', 'real'], choices=['intact', 'oracle', 'real'])
            s.add_argument('--limit', type=int, default=None, help='only N random letters per piece count (fixed seed)')
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    dev = pick_device()
    {'intact': cmd_intact, 'pieces': cmd_pieces, 'fusion': cmd_fusion, 'reassemble': cmd_reassemble}[a.cmd](a, dev)
