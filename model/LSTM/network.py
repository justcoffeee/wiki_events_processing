"""Shared sentence BiLSTM followed by a pair MLP. No ID/year features."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class PairBiLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=96, hidden_size=64, classifier_dim=64, dropout=.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(nn.Linear(hidden_size*8, classifier_dim), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(classifier_dim, 2))

    def encode(self, ids, lengths):
        packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.encoder(packed)
        return torch.cat((hidden[-2], hidden[-1]), dim=-1)

    def compare(self, representations, a, b):
        left, right = representations[a], representations[b]
        return self.classifier(torch.cat((left, right, torch.abs(left-right), left*right), dim=-1))

    def forward(self, ids, lengths, a, b):
        return self.compare(self.encode(ids, lengths), a, b)
