"""ECAPA-TDNN implemented from scratch (random init, no pretrained weights)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    def __init__(self, channels, ratio=16):
        super().__init__()
        h = max(8, channels // ratio)
        self.fc1 = nn.Linear(channels, h)
        self.fc2 = nn.Linear(h, channels)

    def forward(self, x):
        s = x.mean(dim=-1)
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s)))).unsqueeze(-1)
        return x * s


class Res2Block(nn.Module):
    """SE-Res2Net block with dilated temporal convolutions."""
    def __init__(self, channels=384, scale=8, dilation=2):
        super().__init__()
        assert channels % scale == 0
        self.scale = scale
        w = channels // scale
        self.conv1 = nn.Sequential(nn.Conv1d(channels, channels, 1, bias=False), nn.BatchNorm1d(channels), nn.ReLU())
        self.convs = nn.ModuleList([
            nn.Sequential(nn.Conv1d(w, w, 3, padding=dilation, dilation=dilation, bias=False),
                          nn.BatchNorm1d(w), nn.ReLU())
            for _ in range(scale - 1)
        ])
        self.conv2 = nn.Sequential(nn.Conv1d(channels, channels, 1, bias=False), nn.BatchNorm1d(channels))
        self.se = SEBlock(channels)
        self.act = nn.ReLU()

    def forward(self, x):
        y = self.conv1(x)
        chunks = torch.chunk(y, self.scale, dim=1)
        out = [chunks[0]]
        prev = chunks[0]
        for i, conv in enumerate(self.convs):
            prev = conv(prev + chunks[i + 1])
            out.append(prev)
        y = torch.cat(out, dim=1)
        y = self.conv2(y)
        y = self.se(y)
        return self.act(x + y)


class AttentiveStatsPool(nn.Module):
    """Masked attentive mean + standard deviation pooling."""
    def __init__(self, in_dim, bottleneck=128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(in_dim, bottleneck, 1), nn.Tanh(), nn.Conv1d(bottleneck, in_dim, 1))

    def forward(self, x, mask=None):
        # x: (B,F,T), mask: (B,T) bool True=valid
        if mask is None:
            mask = torch.ones(x.size(0), x.size(2), dtype=torch.bool, device=x.device)
        attn = self.attention(x)
        attn = attn.masked_fill(~mask.unsqueeze(1), -1e4)
        w = torch.softmax(attn, dim=-1)
        mu = torch.sum(w * x, dim=-1)
        var = torch.sum(w * (x - mu.unsqueeze(-1)) ** 2, dim=-1)
        sigma = torch.sqrt(torch.clamp(var, min=1e-4))
        return torch.cat([mu, sigma], dim=1)


class ECAPA_TDNN(nn.Module):
    """From-scratch ECAPA-TDNN for 6-language utterance-level identification
    (Kannada, Hindi, Tamil, Telugu, Marathi, English)."""
    def __init__(self, n_mels=80, channels=384, scale=8, emb_dim=256, num_classes=6, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, channels, 5, padding=2, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU())
        self.block1 = Res2Block(channels, scale=scale, dilation=2)
        self.block2 = Res2Block(channels, scale=scale, dilation=3)
        self.block3 = Res2Block(channels, scale=scale, dilation=4)
        mfa_dim = channels * 3
        self.mfa = nn.Sequential(
            nn.Conv1d(mfa_dim, mfa_dim, 1, bias=False), nn.BatchNorm1d(mfa_dim), nn.ReLU())
        self.pool = AttentiveStatsPool(mfa_dim)
        self.embedding = nn.Sequential(
            nn.BatchNorm1d(mfa_dim * 2),
            nn.Linear(mfa_dim * 2, emb_dim),
            nn.BatchNorm1d(emb_dim))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, x, mask=None):
        # x: (B,80,T)
        y0 = self.stem(x)
        y1 = self.block1(y0)
        y2 = self.block2(y1)
        y3 = self.block3(y2)
        y = self.mfa(torch.cat([y1, y2, y3], dim=1))
        p = self.pool(y, mask=mask)
        emb = self.embedding(p)
        logits = self.classifier(self.dropout(emb))
        return logits, emb


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
