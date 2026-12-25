"""CNN + BiLSTM hybrid model (E4)."""
import torch
import torch.nn as nn


class CNNBiLSTM(nn.Module):
    def __init__(self, n_mels=128, n_time=29, filters=(32, 64),
                 lstm_hidden=128, lstm_layers=1, num_classes=6, dropout=0.3):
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
        self.fc = nn.Linear(out_size, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.dim()==3:
            x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.relu1(self.bn1(x))
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(self.bn2(x))
        x = self.pool2(x)
        # x: (B, C, F', T') -> pool freq -> (B, T', C)
        x = x.mean(dim=2)  # (B, C, T')
        x = x.transpose(1, 2).contiguous()  # (B, T', C)
        h, _ = self.lstm(x)
        h = h.mean(dim=1)
        h = self.dropout(h)
        return self.fc(h)
