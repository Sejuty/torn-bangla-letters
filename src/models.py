import torch
import torch.nn as nn
from torchvision.models import resnet18


class SmallCNN(nn.Module):
    """4 conv blocks: quick sanity-check model."""
    def __init__(self, n_classes=50):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def resnet18_1ch(n_classes=50, maxpool=False):
    """ResNet18 for 1-channel 64x64 input with a 3x3 stride-1 stem.
    maxpool=False: no max-pool, 64x64 maps in layer1 (~5 h per 30-epoch E0 run on the M4 Air).
    maxpool=True:  keep the 3x3 stride-2 max-pool, 32x32 maps in layer1 (~3.5x faster, ~1.5 h)."""
    m = resnet18(weights=None, num_classes=n_classes)
    m.conv1 = nn.Conv2d(1, 64, 3, stride=1, padding=1, bias=False)
    if not maxpool:
        m.maxpool = nn.Identity()
    return m


MODELS = {'cnn': SmallCNN,
          'resnet18': resnet18_1ch,
          'resnet18mp': lambda n: resnet18_1ch(n, maxpool=True)}


def build(name, n_classes=50):
    return MODELS[name](n_classes)


def split_classifier(name, model):
    """Turn a single-image classifier into (encoder -> feature vector, final linear layer)."""
    if name == 'cnn':
        lin = model.head[-1]
        model.head[-1] = nn.Identity()
    else:
        lin = model.fc
        model.fc = nn.Identity()
    return model, lin


class SetFusion(nn.Module):
    """E3: shared encoder per piece, order-free pooling over pieces, then classify.
    Pieces are encoded individually (padding slots never reach the encoder or its BatchNorm)."""
    def __init__(self, backbone='cnn', pool='attn', n_classes=50):
        super().__init__()
        self.backbone = backbone
        self.enc, self.cls = split_classifier(backbone, build(backbone, n_classes))
        d = self.cls.in_features
        self.pool = pool
        if pool == 'attn':
            self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x, mask):
        B, K = mask.shape
        f = x.new_zeros(B, K, self.cls.in_features)
        f[mask] = self.enc(x[mask])
        m = mask.unsqueeze(-1)
        if self.pool == 'mean':
            z = (f * m).sum(1) / m.sum(1).clamp(min=1)
        elif self.pool == 'max':
            z = f.masked_fill(~m, float('-inf')).max(1).values
        else:
            w = self.att(f).squeeze(-1).masked_fill(~mask, float('-inf')).softmax(1)
            z = (w.unsqueeze(-1) * f).sum(1)
        return self.cls(z)

    def init_from_single(self, state):
        """Start from a trained single-image model (E2): encoder + classifier weights."""
        full = build(self.backbone); full.load_state_dict(state)
        enc, lin = split_classifier(self.backbone, full)
        self.enc.load_state_dict(enc.state_dict()); self.cls.load_state_dict(lin.state_dict())


def pick_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


if __name__ == '__main__':  # smoke test: forward pass on the chosen device
    dev = pick_device()
    for name in MODELS:
        m = build(name).to(dev)
        out = m(torch.randn(8, 1, 64, 64, device=dev))
        print(name, dev, 'out', tuple(out.shape), 'params', f'{sum(p.numel() for p in m.parameters())/1e6:.2f}M')
