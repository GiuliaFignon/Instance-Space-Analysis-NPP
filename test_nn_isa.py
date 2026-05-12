import torch
import torch.nn as nn
from torch.ao.nn.quantized.functional import threshold
from torch.utils.data import DataLoader, TensorDataset, random_split, WeightedRandomSampler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class SimpleFeedforward(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super(SimpleFeedforward, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, 2)

        )
        self.decoder = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(p=0.2),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size)
        )

        self.predictor = nn.Sequential(
            nn.Linear(2, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights using Xavier/Glorot initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Xavier initialization for weights
                nn.init.xavier_uniform_(module.weight)
                # Initialize biases to zero
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):

        z = self.encoder(x)
        x_hat = self.decoder(z)
        prediction = self.predictor(z)
        return z, x_hat, prediction

    def evaluate(self, x):
        with torch.no_grad():
            return self.forward(x)

