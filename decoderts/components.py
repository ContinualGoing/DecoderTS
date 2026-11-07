"""DecoderTS components. Adapted RevIN code retains its upstream MIT notice."""


import torch
from torch import nn


class MovingAvg(nn.Module):
    """Endpoint-padded moving average on [batch, variables, time]."""

    def __init__(self, kernel_size, stride):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, :, 0:1].repeat(1, 1, (self.kernel_size - 1) // 2)
        end = x[:, :, -1:].repeat(1, 1, (self.kernel_size - 1) // 2)
        x = torch.cat([front, x, end], dim=2)
        x = self.avg(x)
        return x


class SeriesDecomp(nn.Module):
    """Split a sequence into residual and moving-average trend."""

    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return (res, moving_mean)


class RevIN(nn.Module):
    """Reversible instance normalization; see THIRD_PARTY_NOTICES.md."""

    def __init__(self, num_features: int, eps: float=1e-05, affine: bool=True):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self._init_params()

    def _init_params(self):
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def forward(self, x, mode: str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        return x

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * 1e-05)
        x = x * self.stdev
        x = x + self.mean
        return x


class LatentTSMixerBlock(nn.Module):
    """Residual feature and variable mixing in latent space."""

    def __init__(self, d_model, n_vars, dropout=0.1):
        super(LatentTSMixerBlock, self).__init__()
        self.norm_feat = nn.BatchNorm1d(n_vars)
        self.feat_mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.norm_channel = nn.BatchNorm1d(n_vars)
        self.channel_mixer = nn.Sequential(nn.Linear(n_vars, n_vars), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        res = x
        x = self.norm_feat(x)
        x = self.feat_mlp(x)
        x = x + res
        res = x
        x = self.norm_channel(x)
        x = x.permute(0, 2, 1)
        x = self.channel_mixer(x)
        x = x.permute(0, 2, 1)
        x = x + res
        return x


class LatentEncoder(nn.Module):
    """Stacked latent mixing blocks with a final layer norm."""

    def __init__(self, d_model, n_vars, n_layers=4, dropout=0.1):
        super(LatentEncoder, self).__init__()
        self.layers = nn.ModuleList([LatentTSMixerBlock(d_model, n_vars, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class ExpertTrend(nn.Module):
    """Linear projection of the decomposed trend."""

    def __init__(self, seq_len, pred_len):
        super(ExpertTrend, self).__init__()
        self.linear = nn.Linear(seq_len, pred_len)

    def forward(self, x_raw, x_latent):
        return self.linear(x_raw)


class ExpertLocal(nn.Module):
    """Convolutional projection of the decomposed residual."""

    def __init__(self, seq_len, pred_len):
        super(ExpertLocal, self).__init__()
        self.pad = seq_len // 2
        self.conv = nn.Sequential(nn.Conv1d(1, 4, kernel_size=3, padding=1), nn.GELU(), nn.Conv1d(4, 1, kernel_size=3, padding=1))
        self.proj = nn.Linear(seq_len, pred_len)

    def forward(self, x_raw, x_latent):
        B, N, S = x_raw.shape
        x = x_raw.reshape(B * N, 1, S)
        x = self.conv(x)
        x = x.reshape(B, N, S)
        return self.proj(x)


class ExpertGlobal(nn.Module):
    """MLP prediction from encoded latent representations."""

    def __init__(self, d_model, pred_len, dropout=0.1):
        super(ExpertGlobal, self).__init__()
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, pred_len))

    def forward(self, x_raw, x_latent):
        return self.mlp(x_latent)
