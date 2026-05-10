import torch
import torch.nn as nn
import torch.nn.functional as F


class DLinear(nn.Module):
    """
    DLinear: Decomposition Linear Model
    Simple linear model with seasonal-trend decomposition
    """
    def __init__(self, configs):
        super(DLinear, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        # Decomposition kernel size
        kernel_size = 25
        self.decomposition = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=kernel_size//2)

        # Linear layers for trend and seasonal
        self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)
        self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x):
        # x: [Batch, Input length, Channel]
        seasonal_init = x - self.decomposition(x.permute(0, 2, 1)).permute(0, 2, 1)
        trend_init = self.decomposition(x.permute(0, 2, 1)).permute(0, 2, 1)

        seasonal_output = self.Linear_Seasonal(seasonal_init.permute(0, 2, 1)).permute(0, 2, 1)
        trend_output = self.Linear_Trend(trend_init.permute(0, 2, 1)).permute(0, 2, 1)

        x = seasonal_output + trend_output
        return x


class NLinear(nn.Module):
    """
    NLinear: Normalization Linear Model
    Simple linear model with instance normalization
    """
    def __init__(self, configs):
        super(NLinear, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        # Linear layer
        self.Linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x):
        # x: [Batch, Input length, Channel]
        # Instance normalization
        seq_last = x[:, -1:, :].detach()
        x = x - seq_last
        x = self.Linear(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = x + seq_last
        return x


class Model(nn.Module):
    """Wrapper for compatibility"""
    def __init__(self, configs):
        super(Model, self).__init__()
        if hasattr(configs, 'model'):
            if configs.model == 'DLinear':
                self.model = DLinear(configs)
            elif configs.model == 'NLinear':
                self.model = NLinear(configs)
            else:
                raise ValueError(f"Unknown model: {configs.model}")
        else:
            # Default to DLinear
            self.model = DLinear(configs)

    def forward(self, x, x_mark=None, dec_inp=None, y_mark=None):
        return self.model(x)
