"""Deep CNN model (E3): five blocks with filters [32, 64, 128, 256, 256]."""
import torch.nn as nn


class DeepCNN(nn.Module):
    def __init__(self, n_mels=128, n_time=29, filters=(32, 64, 128, 256, 256),
                 num_classes=6, dropout=0.3):
        super().__init__()
        self.blocks = nn.ModuleList()
        in_ch = 1
        for f in filters:
            block = nn.Sequential(
                nn.Conv2d(in_ch, f, kernel_size=3, padding=1),
                nn.BatchNorm2d(f),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
            self.blocks.append(block)
            in_ch = f
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_ch, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        if x.dim()==3:
            x = x.unsqueeze(1)
        for block in self.blocks:
            x = block(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)
