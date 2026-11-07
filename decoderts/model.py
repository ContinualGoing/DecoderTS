"""The complete three-expert DecoderTS model with Sinkhorn OT routing."""
from dataclasses import dataclass

import torch
from torch import nn

from .components import (
    ExpertGlobal, ExpertLocal, ExpertTrend, LatentEncoder, RevIN, SeriesDecomp,
)


@dataclass(frozen=True)
class ModelConfig:
    seq_len: int = 96
    pred_len: int = 96
    enc_in: int = 7
    d_model: int = 128
    e_layers: int = 2
    drop_out: float = 0.1
    moving_avg: int = 49
    hour_length: int = 24
    ot_eps: float = 0.1
    ot_iters: int = 10

    def __post_init__(self):
        for name in ("seq_len", "pred_len", "enc_in", "d_model", "e_layers",
                     "moving_avg", "hour_length", "ot_iters"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model < 2:
            raise ValueError("d_model must be at least 2")
        if not 0 <= self.drop_out < 1:
            raise ValueError("drop_out must be in [0, 1)")
        if not self.ot_eps > 0:
            raise ValueError("ot_eps must be positive")


class LatentRouter(nn.Module):
    """Dense routing over three experts with uniform OT capacity targets.

    The transport problem couples all batch-variable tokens. Finite Sinkhorn
    iterations are followed by row normalization, as in the original model.
    """

    def __init__(self, d_model, ot_eps=0.1, ot_iters=10):
        super().__init__()
        self.ot_eps = ot_eps
        self.ot_iters = ot_iters
        self.mapper = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 3),
        )

    def forward(self, x_latent):
        logits = self.mapper(x_latent)
        batch, variables, experts = logits.shape
        tokens = batch * variables
        scores = logits.reshape(tokens, experts)
        finite_mask = torch.isfinite(scores)
        scores = torch.where(finite_mask, scores, torch.full_like(scores, -1e9))
        scores = scores - scores.amax(dim=-1, keepdim=True)
        kernel = torch.exp(scores / max(self.ot_eps, 1e-8)) * finite_mask.float()
        kernel = kernel + 1e-8
        a = torch.full((tokens,), 1.0 / tokens, device=logits.device, dtype=logits.dtype)
        b = torch.full((experts,), 1.0 / experts, device=logits.device, dtype=logits.dtype)
        u, v = torch.ones_like(a), torch.ones_like(b)
        for _ in range(self.ot_iters):
            kv = torch.matmul(kernel, v.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            u = a / kv
            ktu = torch.matmul(kernel.transpose(0, 1), u.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            v = b / ktu
        plan = u.unsqueeze(-1) * kernel * v.unsqueeze(0)
        weights = plan / plan.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return weights.reshape(batch, variables, experts)


class DecoderTS(nn.Module):
    """Forecast [B, pred_len, enc_in] from [B, seq_len, enc_in].

    hour_index is the hour (0--23 with the standard loader) at the first
    forecast timestamp, with shape [B]. A sequence of indices [B, T] is also
    accepted and its embeddings are averaged, matching the original model.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.revin = RevIN(config.enc_in)
        kernel = config.moving_avg + (config.moving_avg % 2 == 0)
        self.decomp = SeriesDecomp(kernel)
        self.hour_emb = nn.Embedding(config.hour_length, config.d_model)
        self.variate_emb = nn.Parameter(torch.randn(config.enc_in, config.d_model))
        nn.init.xavier_uniform_(self.variate_emb)
        self.input_proj = nn.Linear(config.seq_len, config.d_model)
        self.encoder = LatentEncoder(
            config.d_model, config.enc_in, config.e_layers, config.drop_out,
        )
        self.expert_trend = ExpertTrend(config.seq_len, config.pred_len)
        self.expert_local = ExpertLocal(config.seq_len, config.pred_len)
        self.expert_global = ExpertGlobal(config.d_model, config.pred_len, config.drop_out)
        self.router = LatentRouter(config.d_model, config.ot_eps, config.ot_iters)
        self.final_mixer = nn.Sequential(
            nn.Conv1d(config.enc_in, config.enc_in, 1),
            nn.GELU(),
            nn.Conv1d(config.enc_in, config.enc_in, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, hour_index):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.config.seq_len, self.config.enc_in):
            raise ValueError("x must have shape [batch, seq_len, enc_in]")
        if hour_index.ndim not in (1, 2) or hour_index.shape[0] != x.shape[0]:
            raise ValueError("hour_index must have shape [batch] or [batch, time]")
        hour_index = hour_index.to(device=x.device, dtype=torch.long)
        x_raw = self.revin(x, "norm").permute(0, 2, 1)
        residual, trend = self.decomp(x_raw)
        time_emb = self.hour_emb(hour_index)
        if hour_index.ndim == 2:
            time_emb = time_emb.mean(dim=1)
        latent = self.input_proj(x_raw) + time_emb.unsqueeze(1) + self.variate_emb.unsqueeze(0)
        encoded = self.encoder(latent)
        experts = torch.stack([
            self.expert_trend(trend, encoded),
            self.expert_local(residual, encoded),
            self.expert_global(x_raw, encoded),
        ], dim=-1)
        weights = self.router(encoded)
        forecast = torch.sum(weights.unsqueeze(2) * experts, dim=-1)
        forecast = forecast.permute(0, 2, 1)
        refinement = self.final_mixer(forecast.permute(0, 2, 1)).permute(0, 2, 1)
        forecast = forecast + self.alpha * refinement
        return self.revin(forecast, "denorm")
