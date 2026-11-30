"""SpoofNet: ResNet-style CNN + BiGRU + attention pooling, plus a small baseline."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != (1, 1) or cin != cout:
            self.short = nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        s = x if self.short is None else self.short(x)
        return F.relu(y + s)


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x):              # (B, T, D)
        w = torch.softmax(self.score(x), dim=1)
        return (w * x).sum(dim=1)


class SpoofNet(nn.Module):
    def __init__(self, n_feat=80, base=32, d=128, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base), nn.ReLU())
        self.blocks = nn.Sequential(
            ResBlock(base, base),
            ResBlock(base, base * 2, (2, 2)),
            ResBlock(base * 2, base * 4, (2, 2)))
        self.fpool = nn.AdaptiveAvgPool2d((4, None))   # fixes freq size, keeps time
        self.proj = nn.Linear(base * 4 * 4, d)
        self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.attn = AttnPool(d)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d, 2)      # logits: [real, spoof]

    def forward(self, x):              # (B, 1, F, T)
        x = self.fpool(self.blocks(self.stem(x)))      # (B, C, 4, T')
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)
        x = F.relu(self.proj(x))
        x, _ = self.gru(x)
        return self.fc(self.drop(self.attn(x)))


class BaselineCNN(nn.Module):
    def __init__(self, n_feat=80, dropout=0.3):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

        self.net = nn.Sequential(
            blk(1, 16), blk(16, 32), blk(32, 64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(64, 2))

    def forward(self, x):
        return self.net(x)
