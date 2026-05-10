import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
import math
from typing import Optional

# Optional dependency for Neural ODEs
try:
    from torchdiffeq import odeint as _odeint_fn
    _HAS_TORCHDIFFEQ = True
except ImportError:
    _HAS_TORCHDIFFEQ = False


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(
            self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {'h': 4, 't': 5, 's': 6,
                    'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class ODEFunc(nn.Module):
    """Simple ODE function for hidden state evolution: dh/dt = f(h, t)."""
    def __init__(self, dim, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, dim)
        )

    def forward(self, t, h):
        return self.net(h)


class HybridAdaptiveTimeEncoding(nn.Module):
    """Hybrid Adaptive Time Encoding (HATE).

    Combines three complementary time representations:
    1. Dynamic periodic encoding (data-driven periodogram detection)
    2. Learnable frequency components (adaptable to data characteristics)
    3. Relative positional encoding (providing sequence context)

    Class-level ablation config (set from run.py before model construction):
        _alpha_init: float, initial value for amplification factor beta (default 0.1)
        _disable_periodic: bool, if True skip E_dyn (default False)
        _fixed_periods: list or None, use fixed periods instead of FFT detection
        _k_dyn: int, number of top dominant frequencies to detect (default 3)
        _k_learn: int, number of learnable frequencies (default 8)
        _d_dyn/_d_learn/_d_pos: int or None, override dimension allocation (None=default ratio)
    """

    # Class-level ablation config
    _alpha_init = 0.1
    _disable_periodic = False
    _fixed_periods = None
    _k_dyn = 3       # Number of top dominant frequencies
    _k_learn = 8     # Number of learnable frequencies
    _d_dyn = None    # Override d_periodic (None = default 3*d_model//8)
    _d_learn = None  # Override d_learnable
    _d_pos = None    # Override d_pos

    def __init__(self, d_model: int, k: int = 8, ode_hidden: Optional[int] = None):
        # We use k for the number of learnable frequencies for backward compatibility
        # ode_hidden is ignored but kept for API compatibility
        super().__init__()

        # Read ablation config from class-level settings
        self.alpha_init = self.__class__._alpha_init
        self.disable_periodic = self.__class__._disable_periodic
        self.fixed_periods = self.__class__._fixed_periods
        self.K_dyn = self.__class__._k_dyn
        k_learn = self.__class__._k_learn

        # Ensure dimensions are valid
        assert d_model % 8 == 0, "d_model must be divisible by 8"

        # Dimension allocation (configurable via class-level _d_dyn/_d_learn/_d_pos)
        if self.__class__._d_dyn is not None:
            self.d_periodic = self.__class__._d_dyn
            self.d_learnable = self.__class__._d_learn
            self.d_pos = self.__class__._d_pos
        else:
            self.d_periodic = 3 * d_model // 8  # 192 for d_model=512
            self.d_learnable = 3 * d_model // 8  # 192 for d_model=512
            self.d_pos = d_model // 4           # 128 for d_model=512
        self.max_len = 5000              # Maximum sequence length for positional encoding

        # 1. Dynamic periodic encoding components (periodogram-based)
        if not self.disable_periodic:
            self.dyn_proj = nn.Linear(self.K_dyn, self.d_periodic, bias=False)
        else:
            # When periodic encoding is disabled, learnable gets the extra dimensions
            self.d_learnable = self.d_periodic + self.d_learnable

        # 2. Learnable frequency components with amplification factor beta
        self.k = k_learn  # Number of learnable frequencies (from class config)
        self.beta = nn.Parameter(torch.tensor(self.alpha_init))  # amplification factor
        self.frequencies = nn.Parameter(torch.randn(k_learn) * 0.02)
        self.phase_shifts = nn.Parameter(torch.zeros(k_learn))
        self.amplitudes = nn.Parameter(torch.ones(k_learn))  # per-frequency amplitude modulation
        self.learnable_proj = nn.Linear(2 * k_learn, self.d_learnable)

        # 3. Positional encoding (fixed buffer, not learnable)
        pe = self._build_position_encoding()
        self.register_buffer('position_enc', pe)

        # Layer normalization and dropout for better training dynamics
        d_total = (0 if self.disable_periodic else self.d_periodic) + self.d_learnable + self.d_pos
        self.layer_norm = nn.LayerNorm(d_total)
        self.dropout = nn.Dropout(0.1)

    def _build_position_encoding(self):
        """Build fixed sinusoidal positional encodings."""
        position = torch.arange(self.max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_pos, 2) * -(math.log(10000.0) / self.d_pos))
        pe = torch.zeros(1, self.max_len, self.d_pos)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe

    def _get_dynamic_periodic(self, x, device):
        """Detect dominant periods from input sequence using periodogram analysis.

        Args:
            x: Input sequence tensor [B, T, C]

        Returns:
            dominant_frequencies: List of top-K_dyn dominant frequencies
        """
        # Use first channel for periodogram: [B, T, C] -> [B, T]
        x_single = x[:, :, 0]

        # Compute periodogram via FFT
        fft_result = torch.fft.rfft(x_single)  # [B, T//2+1]
        power_spectrum = torch.abs(fft_result) ** 2  # [B, T//2+1]

        # Average power spectrum over batch for stable frequency detection
        avg_power = power_spectrum.mean(dim=0)  # [T//2+1]

        # Find top-K dominant peaks (skip DC component at index 0)
        n_peaks = min(self.K_dyn, avg_power.shape[0] - 1)
        top_k = torch.topk(avg_power[1:], n_peaks)
        dominant_frequencies = (top_k.indices + 1).float().cpu().tolist()  # +1 to restore original indices

        return dominant_frequencies

    def _get_periodic_features(self, t, device, dominant_freqs):
        """Generate periodic features from detected dominant frequencies.

        Args:
            t: Normalized time positions [B, L, 1]
            device: torch device
            dominant_freqs: List of dominant frequencies

        Returns:
            features: Tensor [B, L, K_dyn]
        """
        features = []
        for freq in dominant_freqs:
            feat = torch.sin(2 * math.pi * freq * t)  # [B, L, 1]
            features.append(feat)
        return torch.cat(features, dim=-1)  # [B, L, K_dyn]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x is the sequence tensor used only to derive shape & device."""
        B, L = x.shape[0], x.shape[1]
        device = x.device

        # Generate normalized time positions [0,1]
        t = torch.linspace(0, 1, L, device=device).view(1, L, 1).repeat(B, 1, 1)  # [B, L, 1]

        parts = []

        # 1. Dynamic periodic encoding (data-driven)
        if not self.disable_periodic:
            if self.fixed_periods is not None:
                # Ablation: use fixed periods instead of FFT detection
                periodic_features = self._get_periodic_features(t, device, self.fixed_periods[:self.K_dyn])
            else:
                dominant_freqs = self._get_dynamic_periodic(x, device)
                periodic_features = self._get_periodic_features(t, device, dominant_freqs)

            periodic_encoding = self.dyn_proj(periodic_features)  # [B, L, d_periodic]
            parts.append(periodic_encoding)

        # 2. Learnable frequency features with amplification factor beta
        freqs = torch.abs(self.beta * self.frequencies).view(1, 1, -1)
        phases = self.phase_shifts.view(1, 1, -1)
        amps = self.amplitudes.view(1, 1, -1)
        args = 2 * math.pi * t * freqs + phases
        learnable_features = torch.cat([amps * torch.sin(args), amps * torch.cos(args)], dim=-1)  # [B, L, 2k]
        learnable_encoding = self.learnable_proj(learnable_features)  # [B, L, d_learnable]
        parts.append(learnable_encoding)

        # 3. Positional encoding
        position_encoding = self.position_enc[:, :L, :].expand(B, -1, -1)  # [B, L, d_pos]
        parts.append(position_encoding)

        # Combine all encodings
        encoding = torch.cat(parts, dim=-1)

        # Apply normalization and dropout
        encoding = self.layer_norm(encoding)
        encoding = self.dropout(encoding)

        return encoding


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()

        # Value embedding (token-level conv)
        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        # Positional encoding remains useful even with continuous time features
        self.position_embedding = PositionalEmbedding(d_model=d_model)

        # Select temporal embedding
        if embed_type == 'cftode':
            # Continuous Fourier-Time + Neural ODE embedding
            self.temporal_embedding = HybridAdaptiveTimeEncoding(d_model=d_model, ode_hidden=d_model // 2)
        elif embed_type == 'timeF':
            self.temporal_embedding = TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        else:
            self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        elif isinstance(self.temporal_embedding, HybridAdaptiveTimeEncoding):
            # HATE includes its own positional encoding (E_pos branch)
            x = self.value_embedding(
                x) + self.temporal_embedding(x)
        else:
            x = self.value_embedding(
                x) + self.temporal_embedding(x_mark) + self.position_embedding(x)
        return self.dropout(x)


class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        # x: [Batch Variate d_model]
        return self.dropout(x)


class DataEmbedding_wo_pos(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_wo_pos, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        if embed_type == 'cftode':
            self.temporal_embedding = HybridAdaptiveTimeEncoding(d_model=d_model, ode_hidden=d_model // 2)
        elif embed_type == 'timeF':
            self.temporal_embedding = TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        else:
            self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                        freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x)
        elif isinstance(self.temporal_embedding, HybridAdaptiveTimeEncoding):
            # HATE performs FFT-based period detection on the value series
            x = self.value_embedding(x) + self.temporal_embedding(x)
        else:
            x = self.value_embedding(x) + self.temporal_embedding(x_mark)
        return self.dropout(x)


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Backbone, Input encoding: projection of feature vectors onto a d-dim vector space
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars
