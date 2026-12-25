"""CNN + BiLSTM + attention model (E5)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNBiLSTAttention(nn.Module):
    def __init__(self, n_mels=128, n_time=29, filters=(32, 64),
                 lstm_hidden=128, lstm_layers=1, num_classes=6,
                 dropout=0.3, attn_dim=128):
        super().__init__()
        f1, f2 = filters
        self.conv1 = nn.Conv2d(1, f1, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(f1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(f1, f2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(f2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.lstm = nn.LSTM(input_size=f2, hidden_size=lstm_hidden,
                            num_layers=lstm_layers, batch_first=True, bidirectional=True)
        out_size = lstm_hidden * 2
        self.attn_vec = nn.Linear(out_size, attn_dim)
        self.fc = nn.Linear(out_size, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        if x.dim()==3:
            x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.relu1(self.bn1(x))
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(self.bn2(x))
        x = self.pool2(x)
        # x: (B, C, F', T') -> pool freq -> (B, T', C)
        x = x.mean(dim=2)
        x = x.transpose(1, 2).contiguous()
        h, _ = self.lstm(x)  # h: (B, T, out_size)
        # attention over time: alpha_t = softmax(e_t)
        e = torch.tanh(h)  # (B, T, out_size)
        scores = torch.tanh(self.attn_vec(e))  # (B, T, attn_dim)
        scores = scores.sum(dim=-1)  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        alpha = F.softmax(scores, dim=-1)  # (B, T)
        # context = sum_t alpha_t * h_t
        context = (alpha.unsqueeze(-1) * h).sum(dim=1)  # (B, out_size)
        context = self.dropout(context)
        return self.fc(context)
