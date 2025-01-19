import torch.nn as nn


def SharedMLP1D(channels, bias=True):
    return nn.Sequential(*[
        nn.Sequential(
            nn.Conv1d(channels[i - 1], channels[i], (1,), bias=bias),
            nn.BatchNorm1d(channels[i]),
            nn.ReLU()
        )
        for i in range(1, len(channels))
    ])
