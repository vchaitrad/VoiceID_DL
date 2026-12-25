"""SE-ResNet34 for variable-length 80-bin Log-Mel utterance LID, trained from scratch.
All trainable parameters are randomly initialized (PyTorch default/Kaiming).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock2D(nn.Module):
    def __init__(self, channels, ratio=16):
        super().__init__()
        h = max(8, channels // ratio)
        self.fc1 = nn.Linear(channels, h)
        self.fc2 = nn.Linear(h, channels)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s)))).unsqueeze(-1).unsqueeze(-1)
        return x * s


class BasicBlockSE(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock2D(out_ch)
        self.downsample = downsample
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        y = self.se(y)
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.act(y + identity)


class SE_ResNet34(nn.Module):
    """Compatibility: forward(x[B,80,T], mask[B,T] bool) -> (logits[B,num_classes], emb[B,2*512])."""
    def __init__(self, n_mels=80, layers=(3, 4, 6, 3), channels=(64, 128, 256, 512),
                 num_classes=6, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, channels[0], 7, stride=(2, 2), padding=3, bias=False),
            nn.BatchNorm2d(channels[0]), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=(2, 2), padding=1))
        self.cur = channels[0]
        self.stages = nn.ModuleList()
        for i, (n, ch, stride) in enumerate(zip(layers, channels, (1, 2, 2, 2))):
            ds = None
            if stride != 1 or self.cur != ch:
                ds = nn.Sequential(nn.Conv2d(self.cur, ch, 1, stride=stride, bias=False), nn.BatchNorm2d(ch))
            blocks = [BasicBlockSE(self.cur if j == 0 else ch, ch, stride if j == 0 else 1,
                                   ds if j == 0 else None) for j in range(n)]
            self.stages.append(nn.Sequential(*blocks))
            self.cur = ch
        self.bn = nn.BatchNorm1d(self.cur * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.cur * 2, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x, mask=None):
        # x: (B,80,T); add channel dim
        h = x.unsqueeze(1)
        if mask is None:
            mask = torch.ones(x.size(0), x.size(2), dtype=torch.bool, device=x.device)
        h = self.stem(h)
        # downsample mask by total temporal stride of stem/pool/stages (32)
        t_out = h.size(3)
        m = F.interpolate(mask.float().unsqueeze(1), size=t_out, mode='nearest').squeeze(1).bool()
        for stage in self.stages:
            h = stage(h)
            t_out = h.size(3)
            m = F.interpolate(mask.float().unsqueeze(1), size=t_out, mode='nearest').squeeze(1).bool()
        # aggregate frequency, then masked mean + std over time
        y = h.mean(dim=2)  # (B,C,T')
        w = m.float().unsqueeze(1)
        denom = w.sum(dim=-1).clamp(min=1.0)
        mu = (y * w).sum(dim=-1) / denom
        var = (((y - mu.unsqueeze(-1)) ** 2) * w).sum(dim=-1) / denom
        sigma = torch.sqrt(torch.clamp(var, min=1e-4))
        emb = self.bn(torch.cat([mu, sigma], dim=1))
        logits = self.classifier(self.dropout(emb))
        return logits, emb


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
