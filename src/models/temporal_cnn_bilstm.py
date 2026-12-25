"""Lightweight Temporal CNN + BiLSTM for frame-level language ID (from scratch)."""
import torch
import torch.nn as nn


class TemporalCNNBiLSTM(nn.Module):
    def __init__(self, n_mels=80, cnn_channels=128, lstm_hidden=128, lstm_layers=2,
                 num_classes=7, dropout=0.3):
        super().__init__()
        # Temporal CNN: preserves time roughly, downsamples by 2 (20ms resolution)
        self.cnn = nn.Sequential(
            nn.Conv1d(n_mels, cnn_channels, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=5, stride=2, padding=2),  # /2
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=cnn_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden * 2, lstm_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, num_classes),
        )

    def forward(self, x, lengths=None):
        # x: (B, n_mels, T)
        h = self.cnn(x)  # (B, C, T')
        h = h.transpose(1, 2)  # (B, T', C)
        if lengths is not None:
            # lengths in input frames -> output frames after stride 2
            out_lens = torch.clamp((lengths + 1) // 2, min=1)
            packed = nn.utils.rnn.pack_padded_sequence(h, out_lens.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        else:
            out, _ = self.lstm(h)
        logits = self.head(out)  # (B, T', num_classes)
        return logits

    def output_length(self, input_length):
        # conv stride 2 in second layer: floor((L + 2*pad - kernel)/stride + 1)
        # kernel=5,stride=2,pad=2 => floor((L + 4 - 5)/2 + 1) = floor((L-1)/2 + 1) = floor((L+1)/2)
        return (input_length + 1) // 2
