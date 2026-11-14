"""One training script; the experiment is chosen by --mode.

  E0 intact:   python src/train.py --data data_dry --model cnn --epochs 15 --out runs/dry/cnn
  E2 torn:     python src/train.py --mode torn --torn-p 0.5 [--realism no-fibre] ...
  E3 set:      python src/train.py --mode set --pool attn --init runs/dry/e2_cnn/best.pt ...
  python src/train.py ... --resume            # continue from <out>/last.pt
  python src/train.py ... --subset 200 --no-aug --epochs 30   # overfit test (intact mode)
"""
import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from data import make_loaders, TornSingle, TornSet, collate_sets
from models import build, pick_device, SetFusion
from tear import realism_from_flag


def forward(model, batch, dev):
    """Works for single-image batches (x, y) and set batches (x, mask, y)."""
    if len(batch) == 3:
        x, m, y = batch
        return model(x.to(dev), m.to(dev)), y.to(dev)
    x, y = batch
    return model(x.to(dev)), y.to(dev)


def build_loaders(a):
    if a.mode == 'intact':
        return make_loaders(a.data, a.size, a.batch, a.workers, aug=not a.no_aug, subset=a.subset, seed=a.seed)
    rl = realism_from_flag(a.realism)
    kw = dict(batch_size=a.batch, num_workers=a.workers, persistent_workers=a.workers > 0)
    if a.mode == 'torn':  # val: same 50/50 intact/torn mix, but fixed tears so epochs are comparable
        tr = TornSingle(a.data, 'train', a.size, not a.no_aug, a.torn_p, rl)
        va = TornSingle(a.data, 'val', a.size, False, a.torn_p, rl, fixed_seed=1234)
        return DataLoader(tr, shuffle=True, **kw), DataLoader(va, **kw)
    tr = TornSet(a.data, 'train', a.size, not a.no_aug, a.p_intact, rl)
    va = TornSet(a.data, 'val', a.size, False, 0.0, rl, fixed_seed=1234)
    return (DataLoader(tr, shuffle=True, collate_fn=collate_sets, **kw),
            DataLoader(va, collate_fn=collate_sets, **kw))


def build_model(a, dev):
    if a.mode == 'set':
        m = SetFusion(a.model, a.pool)
        if a.init:
            m.init_from_single(torch.load(a.init, map_location='cpu')['model'])
            print('initialised encoder + classifier from', a.init)
        return m.to(dev)
    m = build(a.model)
    if a.init:
        m.load_state_dict(torch.load(a.init, map_location='cpu')['model'])
        print('initialised from', a.init)
    return m.to(dev)


def evaluate(model, loader, dev):
    model.eval()
    correct = n = 0
    loss_sum = 0.0
    with torch.no_grad():
        for batch in loader:
            out, y = forward(model, batch, dev)
            loss_sum += nn.functional.cross_entropy(out, y, reduction='sum').item()
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return loss_sum / n, correct / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--model', default='resnet18', choices=['cnn', 'resnet18', 'resnet18mp'])
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--size', type=int, default=64)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--subset', type=int, default=None, help='use only N train images (overfit test)')
    p.add_argument('--no-aug', action='store_true')
    p.add_argument('--patience', type=int, default=8, help='early stopping on val accuracy')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='runs/e0')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--mode', default='intact', choices=['intact', 'torn', 'set'])
    p.add_argument('--torn-p', type=float, default=0.5, help='torn mode: share of images torn')
    p.add_argument('--p-intact', type=float, default=0.1, help='set mode: share of letters left whole')
    p.add_argument('--realism', default='full', help='full | none | no-fibre | no-loss | no-rotate')
    p.add_argument('--pool', default='attn', choices=['mean', 'max', 'attn'])
    p.add_argument('--init', default=None, help='start from this checkpoint (best.pt of a single-image model)')
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = pick_device()
    os.makedirs(a.out, exist_ok=True)
    tl, vl = build_loaders(a)
    model = build_model(a, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(tl))
    start, best, stale = 0, 0.0, 0

    if a.resume and os.path.exists(f'{a.out}/last.pt'):
        ck = torch.load(f'{a.out}/last.pt', map_location=dev)
        if ck['args']['epochs'] != a.epochs:  # the cosine schedule length is baked into the scheduler state
            raise SystemExit(f'--epochs {a.epochs} != {ck["args"]["epochs"]} in checkpoint; resume with the same value')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        start, best, stale = ck['epoch'] + 1, ck['best'], ck['stale']
        print(f'resumed from epoch {ck["epoch"]} (best val {best:.4f})')

    print(f'device {dev} | mode {a.mode} | model {a.model} | train {len(tl.dataset)} | val {len(vl.dataset)}')
    log = open(f'{a.out}/log.jsonl', 'a')
    for ep in range(start, a.epochs):
        model.train()
        t0 = time.time()
        loss_sum = correct = n = 0
        for batch in tl:
            out, y = forward(model, batch, dev)
            loss = nn.functional.cross_entropy(out, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite loss at epoch {ep}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            loss_sum += loss.item() * len(y); correct += (out.argmax(1) == y).sum().item(); n += len(y)
        if dev.type == 'mps':
            torch.mps.synchronize()
        train_time = time.time() - t0
        vloss, vacc = evaluate(model, vl, dev)
        rec = dict(epoch=ep, train_loss=loss_sum / n, train_acc=correct / n, val_loss=vloss, val_acc=vacc,
                   epoch_sec=round(train_time, 2), imgs_per_sec=round(n / train_time, 1))
        print(json.dumps(rec)); log.write(json.dumps(rec) + '\n'); log.flush()

        if vacc > best:
            best, stale = vacc, 0
            torch.save(dict(model=model.state_dict(), args=vars(a), epoch=ep, val_acc=vacc), f'{a.out}/best.pt')
        else:
            stale += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), args=vars(a),
                        epoch=ep, best=best, stale=stale), f'{a.out}/last.pt')
        if stale >= a.patience:
            print(f'early stop at epoch {ep}')
            break
    print(f'best val acc {best:.4f}')


if __name__ == '__main__':
    main()
