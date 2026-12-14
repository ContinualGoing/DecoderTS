import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft
import math

# ==========================================
# 1. 基础组件 (新增了时间序列分解模块)
# ==========================================
class MovingAvg(nn.Module):
    """
    滑动平均模块，用于提取时间序列的趋势项 (Trend)
    """
    def __init__(self, kernel_size, stride):
        super(MovingAvg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x: [B, N, S]
        # 在序列两端进行 padding，保证滑动平均后序列长度 S 不变
        front = x[:, :, 0:1].repeat(1, 1, (self.kernel_size - 1) // 2)
        end = x[:, :, -1:].repeat(1, 1, (self.kernel_size - 1) // 2)
        x = torch.cat([front, x, end], dim=2)
        x = self.avg(x)
        return x

class SeriesDecomp(nn.Module):
    """
    序列分解模块，将 x_raw 分解为残差/季节项 (seasonal) 和 趋势项 (trend)
    """
    def __init__(self, kernel_size):
        super(SeriesDecomp, self).__init__()
        self.moving_avg = MovingAvg(kernel_size, stride=1)

    def forward(self, x):
        # x: [B, N, S]
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class RevIN(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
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
        if mode == "norm":
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == "denorm":
            x = self._denormalize(x)
        return x

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(
            torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps
        ).detach()

    def _normalize(self, x):
        x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps * 1e-5)
        x = x * self.stdev
        x = x + self.mean
        return x


class PhaseEmbedding(nn.Module):
    def __init__(self, period: int, d_model: int):
        super(PhaseEmbedding, self).__init__()
        self.period = period
        half_dim = d_model // 2
        emb = math.log(10000.0) / (half_dim - 1)
        self.register_buffer(
            "freqs",
            torch.exp(torch.arange(half_dim, dtype=torch.float) * -emb),
        )

    def forward(self, x):
        x = x.float() / self.period * 2 * math.pi
        args = x.unsqueeze(-1) * self.freqs
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return embedding


# ==========================================
# 2. Encoder: Latent TSMixer
# ==========================================
class LatentTSMixerBlock(nn.Module):
    def __init__(self, d_model, n_vars, dropout=0.1):
        super(LatentTSMixerBlock, self).__init__()

        self.norm_feat = nn.BatchNorm1d(n_vars)
        self.feat_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )

        self.norm_channel = nn.BatchNorm1d(n_vars)
        self.channel_mixer = nn.Sequential(
            nn.Linear(n_vars, n_vars),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: [B, N, D]
        res = x
        x = self.norm_feat(x)
        x = self.feat_mlp(x)
        x = x + res

        res = x
        x = self.norm_channel(x)
        x = x.permute(0, 2, 1)  # [B, D, N]
        x = self.channel_mixer(x)
        x = x.permute(0, 2, 1)  # [B, N, D]
        x = x + res

        return x


class LatentEncoder(nn.Module):
    def __init__(self, d_model, n_vars, n_layers=4, dropout=0.1):
        super(LatentEncoder, self).__init__()
        self.layers = nn.ModuleList([
            LatentTSMixerBlock(d_model, n_vars, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


# ==========================================
# 3. Experts
# ==========================================
class ExpertTrend(nn.Module):
    def __init__(self, seq_len, pred_len):
        super(ExpertTrend, self).__init__()
        self.linear = nn.Linear(seq_len, pred_len)

    def forward(self, x_raw, x_latent):
        return self.linear(x_raw)


class ExpertLocal(nn.Module):
    def __init__(self, seq_len, pred_len):
        super(ExpertLocal, self).__init__()
        self.pad = seq_len // 2
        self.conv = nn.Sequential(
            nn.Conv1d(1, 4, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(4, 1, kernel_size=3, padding=1)
        )
        self.proj = nn.Linear(seq_len, pred_len)

    def forward(self, x_raw, x_latent):
        # x_raw: [B, N, S]
        B, N, S = x_raw.shape
        x = x_raw.reshape(B * N, 1, S)
        x = self.conv(x)
        x = x.reshape(B, N, S)
        return self.proj(x)


class ExpertGlobal(nn.Module):
    def __init__(self, d_model, pred_len, dropout=0.1):
        super(ExpertGlobal, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, pred_len)
        )

    def forward(self, x_raw, x_latent):
        return self.mlp(x_latent)


# ====== 可选：季节性专家（长周期卷积）======
class ExpertSeasonal(nn.Module):
    """
    Seasonal expert: 用 kernel + dilation 捕捉日/周周期
    仍然是按变量独立做（reshape B*N）
    """
    def __init__(self, seq_len, pred_len, kernel_size=24, dilation=1, dropout=0.1):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)

        self.conv1 = nn.Conv1d(1, 1, kernel_size=self.kernel_size, dilation=self.dilation, padding=0)
        self.conv2 = nn.Conv1d(1, 1, kernel_size=self.kernel_size, dilation=self.dilation, padding=0)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        self.proj = nn.Linear(seq_len, pred_len)

    def _same_pad(self, x):
        total_pad = self.dilation * (self.kernel_size - 1)
        pad_left = total_pad // 2
        pad_right = total_pad - pad_left
        return F.pad(x, (pad_left, pad_right))

    def forward(self, x_raw, x_latent):
        B, N, S = x_raw.shape
        x = x_raw.reshape(B * N, 1, S)

        x = self._same_pad(x)
        x = self.conv1(x)
        x = self.act(x)
        x = self.drop(x)

        x = self._same_pad(x)
        x = self.conv2(x)
        x = self.act(x)
        x = self.drop(x)

        x = x.reshape(B, N, S)
        return self.proj(x)


# ==========================================
# Router（默认关闭 OT，不影响原实验）
# ==========================================
class LatentRouter(nn.Module):
    def __init__(
        self,
        d_model,
        num_experts=3,
        tau=1.5,
        noise_std=0.1,
        uniform_eps=0.01,
        use_balance_loss=False,
        top_k=0,
        use_ot_routing=False,          # ✅ 新增：默认关闭
        ot_eps=0.05,                   # ✅ 新增
        ot_iters=10,                   # ✅ 新增
        ot_use_uniform_capacity=True   # ✅ 新增
    ):
        super(LatentRouter, self).__init__()
        self.num_experts = num_experts
        self.tau = tau
        self.noise_std = noise_std
        self.uniform_eps = uniform_eps
        self.use_balance_loss = use_balance_loss

        # ✅ 你原来的 Top-K
        self.top_k = top_k

        # ✅ 新增：OT 路由开关（默认关）
        self.use_ot_routing = use_ot_routing
        self.ot_eps = ot_eps
        self.ot_iters = ot_iters
        self.ot_use_uniform_capacity = ot_use_uniform_capacity

        self.mapper = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, num_experts),
        )

        self.balance_loss = 0.0

    def _apply_topk_mask(self, logits):
        # logits: [B, N, E]
        if self.top_k > 0 and self.top_k < self.num_experts:
            topk_vals, topk_indices = torch.topk(logits, self.top_k, dim=-1)
            mask = torch.full_like(logits, float('-inf'))
            logits = mask.scatter(-1, topk_indices, topk_vals)
        return logits

    def _sinkhorn_ot(self, logits):
        """
        logits: [B, N, E]
        return: weights [B, N, E]
        """
        B, N, E = logits.shape
        M = B * N

        scores = logits.reshape(M, E)  # [M, E]

        # 处理 -inf（来自 top-k mask），保持数值稳定
        finite_mask = torch.isfinite(scores)
        safe_scores = torch.where(finite_mask, scores, torch.full_like(scores, -1e9))
        row_max = torch.amax(safe_scores, dim=-1, keepdim=True)
        safe_scores = safe_scores - row_max

        K = torch.exp(safe_scores / max(self.ot_eps, 1e-8)) * finite_mask.float()
        K = K + 1e-8

        # token 边际
        a = torch.full(
            (M,),
            1.0 / M,
            device=logits.device,
            dtype=logits.dtype
        )

        # expert 容量（默认均匀）
        if self.ot_use_uniform_capacity:
            b = torch.full(
                (E,),
                1.0 / E,
                device=logits.device,
                dtype=logits.dtype
            )
        else:
            # 预留接口；默认仍然使用均匀容量，避免影响原逻辑
            b = torch.full(
                (E,),
                1.0 / E,
                device=logits.device,
                dtype=logits.dtype
            )

        u = torch.ones_like(a)
        v = torch.ones_like(b)

        for _ in range(self.ot_iters):
            Kv = torch.matmul(K, v.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            u = a / Kv

            KTu = torch.matmul(K.transpose(0, 1), u.unsqueeze(-1)).squeeze(-1).clamp_min(1e-8)
            v = b / KTu

        Pi = u.unsqueeze(-1) * K * v.unsqueeze(0)   # [M, E]
        Pi = Pi / Pi.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        weights = Pi.reshape(B, N, E)
        return weights

    def forward(self, x_latent):
        logits = self.mapper(x_latent)  # [B, N, E]

        if self.training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std

        # ✅ 你原来的 Top-K 逻辑保留
        logits = self._apply_topk_mask(logits)

        # ✅ 默认 use_ot_routing=False，不影响原实验
        if self.use_ot_routing:
            weights = self._sinkhorn_ot(logits)
        else:
            weights = F.softmax(logits / self.tau, dim=-1)

        # ✅ 你原来的 balance loss 保留
        if self.training and self.use_balance_loss:
            mean_weights = weights.mean(dim=(0, 1))  # [E]
            self.balance_loss = self.num_experts * torch.var(mean_weights, unbiased=False)
        else:
            self.balance_loss = 0.0

        # ✅ 你原来的 uniform smoothing 保留
        if self.uniform_eps > 0:
            weights = (1.0 - self.uniform_eps) * weights + (self.uniform_eps / self.num_experts)

        return weights


# ==========================================
# 主模型（新增 day embedding 等开关）
# ==========================================
class DecoderTS(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = getattr(configs, 'd_model', 512)

        # ===== switches (默认全关：不影响原版) =====
        self.use_day_emb = getattr(configs, "use_day_emb", False)
        self.day_length = getattr(configs, "day_length", 7)

        self.use_phase_fuse = getattr(configs, "use_phase_fuse", False)
        self.phase_scale = None
        if self.use_phase_fuse:
            self.phase_scale = nn.Parameter(torch.tensor(0.5))

        self.use_last_value_skip = getattr(configs, "use_last_value_skip", False)
        self.skip_scale = None
        if self.use_last_value_skip:
            self.skip_scale = nn.Parameter(torch.tensor(0.1))

        self.use_seasonal_expert = getattr(configs, "use_seasonal_expert", False)
        self.seasonal_kernel_size = getattr(configs, "seasonal_kernel_size", 24)
        self.seasonal_dilation = getattr(configs, "seasonal_dilation", 1)

        self.use_balance_loss = getattr(configs, 'use_balance_loss', False)
        self.top_k = getattr(configs, "router_top_k", 0)

        # Router params（保持你原来的默认行为）
        self.router_tau = getattr(configs, "router_tau", 1.0)
        self.router_noise_std = getattr(configs, "router_noise_std", 0.0)
        self.router_uniform_eps = getattr(configs, "router_uniform_eps", 0.00)

        # ✅ 新增：默认关闭，不影响已有实验-这个是主要的。
        self.use_ot_routing = getattr(configs, "use_ot_routing", True)
        self.ot_eps = getattr(configs, "ot_eps", 0.1)
        self.ot_iters = getattr(configs, "ot_iters", 10)
        self.ot_use_uniform_capacity = getattr(configs, "ot_use_uniform_capacity", True)

        # 1. RevIN
        self.revin = RevIN(configs.enc_in)
        
        # ✅ 新增：序列分解模块 (保证内核大小为奇数)
        kernel_size = getattr(configs, 'moving_avg', 49)
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.decomp = SeriesDecomp(kernel_size)

        # 2. Embeddings
        self.hour_emb = nn.Embedding(configs.hour_length, self.d_model)
        if self.use_day_emb:
            # 只有开关开了才实例化，避免 baseline state_dict/随机数消耗改变
            self.day_emb = nn.Embedding(self.day_length, self.d_model)

        self.variate_emb = nn.Parameter(torch.randn(self.enc_in, self.d_model))
        nn.init.xavier_uniform_(self.variate_emb)

        self.phase_embedding = PhaseEmbedding(
            period=getattr(configs, "phase_period", 24), d_model=self.d_model
        )

        # 3. Projection (S -> D)
        self.input_proj = nn.Linear(self.seq_len, self.d_model)

        # 4. Encoder
        self.encoder = LatentEncoder(
            d_model=self.d_model,
            n_vars=self.enc_in,
            n_layers=configs.e_layers,
            dropout=configs.drop_out
        )

        # 5. Experts
        self.expert_trend = ExpertTrend(self.seq_len, self.pred_len)
        self.expert_local = ExpertLocal(self.seq_len, self.pred_len)
        self.expert_global = ExpertGlobal(self.d_model, self.pred_len, dropout=configs.drop_out)

        if self.use_seasonal_expert:
            self.expert_seasonal = ExpertSeasonal(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                kernel_size=self.seasonal_kernel_size,
                dilation=self.seasonal_dilation,
                dropout=configs.drop_out
            )
            num_experts = 4
        else:
            num_experts = 3

        self.router = LatentRouter(
            self.d_model,
            num_experts=num_experts,
            tau=self.router_tau,
            noise_std=self.router_noise_std,
            uniform_eps=self.router_uniform_eps,
            use_balance_loss=self.use_balance_loss,
            top_k=self.top_k,                              # ✅ 修复：原来没传进去
            use_ot_routing=self.use_ot_routing,            # ✅ 默认 False
            ot_eps=self.ot_eps,
            ot_iters=self.ot_iters,
            ot_use_uniform_capacity=self.ot_use_uniform_capacity
        )

        # 6. Final Refinement
        self.final_mixer = nn.Sequential(
            nn.Conv1d(configs.enc_in, configs.enc_in, 1),
            nn.GELU(),
            nn.Conv1d(configs.enc_in, configs.enc_in, 1)
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def get_balance_loss(self):
        return self.router.balance_loss

    def forward(self, x, hour_index, cycle_index=None):
        # x: [B, S, N]
        B, S, N = x.shape
        device = x.device

        # ✅ 保证时间索引和模型参数在同一设备，避免 embedding 报错
        hour_index = hour_index.to(device)
        if cycle_index is not None:
            cycle_index = cycle_index.to(device)

        # 1. RevIN
        x = self.revin(x, "norm")

        # 2. Prepare Inputs
        x_raw = x.permute(0, 2, 1)  # [B, N, S]

        # ✅ 新增：将原始序列分解为季节项 (seasonal_init) 和趋势项 (trend_init)
        seasonal_init, trend_init = self.decomp(x_raw)

        # 3. Latent proj
        x_latent = self.input_proj(x_raw)  # [B, N, D]

        # Prepare time embeddings (保持你原来的 hour 逻辑 + 可选 day/phase)
        if hour_index.dim() == 1:
            h_emb = self.hour_emb(hour_index.long())            # [B, D]
            p_emb = self.phase_embedding(hour_index.long())     # [B, D]
        else:
            h_emb = self.hour_emb(hour_index.long()).mean(dim=1)
            p_emb = self.phase_embedding(hour_index.long()).mean(dim=1)

        time_emb = h_emb  # baseline: 只用 hour

        # ✅ 新增：weekday/day embedding 融合（更贴 Electricity）
        # if self.use_day_emb:
        #     if cycle_index is None:
        #         raise ValueError("use_day_emb=True but cycle_index(day_index) is None.")

        #     if cycle_index.dim() == 0:
        #         cycle_index = cycle_index.unsqueeze(0)
        #     d_emb = self.day_emb(cycle_index.long())     # [B, D]
        #     time_emb = time_emb + d_emb

        # ✅ 可选：融合 phase embedding（你原来算了但没用）
        if self.use_phase_fuse:
            time_emb = time_emb + self.phase_scale * p_emb

        # 融合到 latent
        x_latent = x_latent + time_emb.unsqueeze(1) + self.variate_emb.unsqueeze(0)

        # 4. Encode
        x_encoded = self.encoder(x_latent)  # [B, N, D]

        # 5. Experts (✅ 修改点：将分解后的序列分配给不同的 Expert)
        # out_trend 以分解出的“趋势项”作为输入
        out_trend = self.expert_trend(trend_init, x_encoded)    # [B, N, P]
        # out_local （局部卷积特征）以分解出的“季节/残差项”作为输入
        out_local = self.expert_local(seasonal_init, x_encoded) # [B, N, P]
        # global 专家继续以 x_encoded 作为内部 MLP 输入，第一个参数不影响
        out_global = self.expert_global(x_raw, x_encoded)       # [B, N, P]

        if self.use_seasonal_expert:
            # 同样让可选的季节专家处理季节项
            out_seasonal = self.expert_seasonal(seasonal_init, x_encoded)  # [B, N, P]
            experts = torch.stack([out_trend, out_local, out_global, out_seasonal], dim=-1)  # [B,N,P,4]
        else:
            experts = torch.stack([out_trend, out_local, out_global], dim=-1)                # [B,N,P,3]

        weights = self.router(x_encoded)  # [B, N, E]
        forecast = torch.sum(weights.unsqueeze(2) * experts, dim=-1)  # [B, N, P]

        # ✅ 可选：last value skip（Electricity 常用强 baseline）
        if self.use_last_value_skip:
            last = x_raw[:, :, -1:].expand(-1, -1, self.pred_len)  # [B,N,P]
            forecast = forecast + self.skip_scale * last

        # 6. Final Refinement
        forecast = forecast.permute(0, 2, 1)  # [B, P, N]
        res = forecast

        forecast = forecast.permute(0, 2, 1)  # [B, N, P]
        forecast = self.final_mixer(forecast)
        forecast = forecast.permute(0, 2, 1)  # [B, P, N]

        forecast = res + self.alpha * forecast

        # 7. Denorm
        forecast = self.revin(forecast, "denorm")
        return forecast


# Keep the standard Model(configs) entry point.
Model = DecoderTS
