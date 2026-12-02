"""M0TET network and input front end (linear-bin STFT + frame-to-frame phase difference).

Extracted unchanged from the research code so the released checkpoints load as trained. Use `m0tet.M0TET` for
inference; this module only defines the modules and builds them from a checkpoint's `train_config.yaml`."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.functional as F_
import torchaudio.functional as AF
import torchaudio.transforms as T
from torchaudio.models import Conformer

NUM_BINS = 360
CENTS_PER_BIN = 20
F_REF = 32.70  # C1 in Hz, bin 0



# ---------------------------------------------------------------- network (research code, unchanged)

class RotaryPositionalEncoding(nn.Module):
    """Rotary Positional Encoding (RoPE) for relative position awareness.

    Unlike additive sinusoidal PE, RoPE encodes relative positions by
    rotating query/key vectors, making attention naturally distance-aware.
    """

    def __init__(self, d_model: int, max_len: int = 5000, base: float = 10000.0):
        super().__init__()
        assert d_model % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))
        self.register_buffer("inv_freq", inv_freq)  # (d_model/2,)
        # Pre-compute cos/sin tables
        t = torch.arange(max_len, dtype=torch.float)
        freqs = torch.einsum("i,j->ij", t, inv_freq)  # (max_len, d_model/2)
        self.register_buffer("cos_cached", freqs.cos())  # (max_len, d_model/2)
        self.register_buffer("sin_cached", freqs.sin())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cos and sin tables for sequence length T.

        Args:
            x: (B, T, D) — only used to determine T and device.
        Returns:
            cos: (T, D/2), sin: (T, D/2)
        """
        T = x.size(1)
        return self.cos_cached[:T], self.sin_cached[:T]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half of the hidden dims: [x1, x2] -> [-x2, x1]."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor,
               cos: torch.Tensor, sin: torch.Tensor):
    """Apply RoPE rotation to query and key tensors.

    Args:
        q, k: (B, num_heads, T, head_dim)
        cos, sin: (T, head_dim/2) from RotaryPositionalEncoding
    Returns:
        q_rot, k_rot: same shape as input
    """
    T = q.size(2)
    # (T, head_dim/2) → (1, 1, T, head_dim) by repeating for full dim
    cos_full = torch.cat([cos[:T], cos[:T]], dim=-1)[None, None, :, :]
    sin_full = torch.cat([sin[:T], sin[:T]], dim=-1)[None, None, :, :]

    q_rot = q * cos_full + _rotate_half(q) * sin_full
    k_rot = k * cos_full + _rotate_half(k) * sin_full
    return q_rot, k_rot


class RoPEMultiHeadAttention(nn.Module):
    """Multi-Head Attention with Rotary Positional Encoding."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        H = self.num_heads

        q = self.q_proj(x).view(B, T, H, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)

        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            # additive mask, broadcast over (B, H): shape (T, T) or (1,1,T,T)
            attn = attn + attn_mask
        attn = F_.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class CausalConv1d(nn.Conv1d):
    """Depthwise Conv1d that pads only the past (left) so no future is seen.

    Subclasses nn.Conv1d so parameter keys (.weight/.bias) are identical to a
    plain Conv1d — a streaming model can load non-streaming checkpoints and vice
    versa; only the receptive field shifts from symmetric to causal.
    """

    def __init__(self, *args, **kwargs):
        kwargs["padding"] = 0  # we pad manually on the left
        super().__init__(*args, **kwargs)
        self._left_pad = (self.kernel_size[0] - 1) * self.dilation[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F_.pad(x, (self._left_pad, 0)))


class CausalConv2dTime(nn.Conv2d):
    """Conv2d (input ``(B, C, F, T)``) that is causal along time (last dim):
    time is left-padded by ``kt-1`` and zero-padded on the right; frequency keeps
    symmetric padding. Subclasses nn.Conv2d so .weight/.bias keys are unchanged.
    """

    def __init__(self, in_ch, out_ch, kernel_size, **kwargs):
        kt = kernel_size[1] if isinstance(kernel_size, (tuple, list)) else kernel_size
        kf = kernel_size[0] if isinstance(kernel_size, (tuple, list)) else kernel_size
        kwargs["padding"] = (kf // 2, 0)  # freq symmetric, time handled manually
        super().__init__(in_ch, out_ch, kernel_size, **kwargs)
        self._t_left = (kt - 1) * self.dilation[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F_.pad(x, (self._t_left, 0, 0, 0)))


class ConformerBlockRoPE(nn.Module):
    """Conformer block with RoPE instead of sinusoidal PE.

    Macaron-style: FFN - MHSA(RoPE) - Conv - FFN

    ``causal_conv`` makes the depthwise convolution use past-only padding (zero
    future look-ahead); combined with a right-context-limited attention mask the
    block becomes streaming-capable.
    """

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int,
                 depthwise_conv_kernel_size: int = 31, dropout: float = 0.1,
                 causal_conv: bool = False, use_conv: bool = True):
        super().__init__()
        self.causal_conv = causal_conv
        self.use_conv = use_conv

        # FFN 1 (half-step)
        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )

        # Multi-Head Self-Attention with RoPE
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = RoPEMultiHeadAttention(d_model, num_heads, dropout)
        self.attn_dropout = nn.Dropout(dropout)

        # Convolution module, built only when this block uses one.
        if use_conv:
            # padding affects look-ahead; CausalConv1d keeps the same param keys.
            if causal_conv:
                depthwise = CausalConv1d(d_model, d_model, depthwise_conv_kernel_size,
                                         groups=d_model)
            else:
                depthwise = nn.Conv1d(d_model, d_model, depthwise_conv_kernel_size,
                                      padding=depthwise_conv_kernel_size // 2, groups=d_model)
            self.conv_norm = nn.LayerNorm(d_model)
            self.conv = nn.Sequential(
                nn.Conv1d(d_model, 2 * d_model, 1),  # pointwise, GLU gate
                nn.GLU(dim=1),
                depthwise,
                nn.BatchNorm1d(d_model),
                nn.SiLU(),
                nn.Conv1d(d_model, d_model, 1),  # pointwise
                nn.Dropout(dropout),
            )

        # FFN 2 (half-step)
        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )

        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # FFN 1 (half-step residual)
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))

        # MHSA with RoPE (optionally context-limited via attn_mask)
        x = x + self.attn_dropout(self.attn(self.attn_norm(x), cos, sin, attn_mask))

        # Convolution module, absent in the attention-only variant
        if self.use_conv:
            r = self.conv_norm(x)
            r = self.conv(r.transpose(1, 2)).transpose(1, 2)
            x = x + r

        # FFN 2 (half-step residual)
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))

        return self.final_norm(x)


class ConformerEncoderRoPE(nn.Module):
    """Stack of ConformerBlockRoPE layers with shared RoPE.

    Streaming options (all default to the original non-streaming behaviour):
      - ``causal_conv``: depthwise convs see only past frames.
      - ``attn_left``:  max past frames each frame may attend (None = unlimited).
      - ``attn_right``: max future frames each frame may attend (0 = causal
                        attention; the encoder's algorithmic look-ahead in frames).
      - ``attn_right_layers``: restrict that right context to the first ``n``
                        layers, the rest strictly causal. Total look-ahead is then
                        exactly ``attn_right * n`` instead of ``attn_right * depth``:
                        a causal layer reads only positions ``j <= i``, and those
                        already saw at most ``j + attn_right``, so nothing further
                        is pulled in. This buys a *uniform* look-ahead for every
                        frame -- unlike block-causal, where a frame's future context
                        depends on where it falls in the chunk -- with no state
                        caching or recomputation, so inference stays single-pass.
    With ``causal_conv=True`` and ``attn_right=0`` the whole encoder is causal,
    so end-to-end look-ahead is set entirely by the STFT front-end.
    """

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int,
                 num_layers: int, depthwise_conv_kernel_size: int = 31,
                 dropout: float = 0.1, max_len: int = 5000,
                 causal_conv: bool = False, attn_left: Optional[int] = None,
                 attn_right: Optional[int] = None, chunk_size: Optional[int] = None,
                 attn_right_layers: Optional[int] = None, use_conv: bool = True):
        super().__init__()
        self.rope = RotaryPositionalEncoding(d_model // num_heads, max_len=max_len)
        self.attn_left = attn_left
        self.attn_right = attn_right
        self.chunk_size = chunk_size
        self.attn_right_layers = attn_right_layers
        self.layers = nn.ModuleList([
            ConformerBlockRoPE(d_model, num_heads, ffn_dim,
                               depthwise_conv_kernel_size, dropout,
                               causal_conv=causal_conv, use_conv=use_conv)
            for _ in range(num_layers)
        ])

    def _streaming_mask(self, T: int, device, dtype,
                        right_override: Optional[int] = None) -> Optional[torch.Tensor]:
        """Additive (T, T) attention mask (0 attendable, -inf blocked).

        Two regimes:
          - ``chunk_size`` set: BLOCK-CAUSAL — frame i attends every j whose chunk
            ``j // chunk_size`` <= i's chunk. Within-chunk bidirectional + all past
            chunks; look-ahead = (chunk end - i) <= chunk_size-1 and, crucially,
            does NOT compound with depth (the attendable set is closed under
            composition). ``attn_left`` optionally bounds the past in frames.
          - else banded ``[i-attn_left, i+attn_right]`` (per-frame; attn_right>0
            compounds over layers, so use attn_right=0 for causal).
        """
        idx = torch.arange(T, device=device)
        if right_override is not None:
            # per-layer variant: plain banded mask with the given right context
            rel = idx[None, :] - idx[:, None]
            allowed = rel <= right_override
            if self.attn_left is not None:
                allowed &= rel >= -self.attn_left
            mask = torch.zeros(T, T, device=device, dtype=dtype)
            mask.masked_fill_(~allowed, float("-inf"))
            return mask
        if self.chunk_size is not None:
            cid = idx // self.chunk_size
            allowed = cid[None, :] <= cid[:, None]            # j's chunk <= i's chunk
            if self.attn_left is not None:                    # optional bounded past
                allowed &= (idx[None, :] - idx[:, None]) >= -self.attn_left
        elif self.attn_left is None and self.attn_right is None:
            return None
        else:
            rel = idx[None, :] - idx[:, None]                 # rel[i,j] = j - i
            right = 0 if self.attn_right is None else self.attn_right
            allowed = rel <= right
            if self.attn_left is not None:
                allowed &= rel >= -self.attn_left
        mask = torch.zeros(T, T, device=device, dtype=dtype)
        mask.masked_fill_(~allowed, float("-inf"))
        return mask

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cos, sin = self.rope(x)
        T = x.size(1)
        if self.attn_right_layers is not None and self.attn_right:
            # right context only in the leading layers; the rest are causal, which
            # caps total look-ahead at attn_right * attn_right_layers
            look = self._streaming_mask(T, x.device, x.dtype,
                                        right_override=self.attn_right)
            causal = self._streaming_mask(T, x.device, x.dtype, right_override=0)
            for i, layer in enumerate(self.layers):
                x = layer(x, cos, sin, look if i < self.attn_right_layers else causal)
            return x, lengths
        attn_mask = self._streaming_mask(T, x.device, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)
        return x, lengths



class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding.

    torchaudio's Conformer does not include positional encoding,
    so we add it before the encoder layers.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D)"""
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class LearnablePositionalEncoding(nn.Module):
    """Learnable positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D)"""
        positions = torch.arange(x.size(1), device=x.device)
        x = x + self.pe(positions).unsqueeze(0)
        return self.dropout(x)




class HCQTPreNet(nn.Module):
    """Conv2D pre-net: reduce HCQT (B, H, T, F) → (B, T, d_model).

    Uses Conv2D layers to merge harmonic channels and compress the
    frequency dimension, then projects to the Conformer dimension.
    """

    def __init__(
        self,
        n_harmonics: int = 6,
        n_freq_bins: int = 360,
        d_model: int = 256,
        causal_time: bool = False,
    ):
        super().__init__()
        # The two 3x3 convs span time; make them causal for streaming. The final
        # 1x1 conv does not span time. CausalConv2dTime preserves param keys.
        Conv3 = CausalConv2dTime if causal_time else nn.Conv2d
        c3_kw = {} if causal_time else {"padding": (1, 1)}
        self.conv = nn.Sequential(
            Conv3(n_harmonics, 32, (3, 3), **c3_kw),
            nn.BatchNorm2d(32),
            nn.GELU(),
            Conv3(32, 64, (3, 3), **c3_kw),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, (1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Linear(n_freq_bins, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, H, T, F) → (B, T, d_model)"""
        x = x.permute(0, 1, 3, 2)  # (B, H, F, T) for Conv2d
        x = self.conv(x)  # (B, 1, F, T)
        x = x.squeeze(1).permute(0, 2, 1)  # (B, T, F)
        return self.proj(x)



class CellFusionMLP(nn.Module):
    """Per-(t, k) cell MLP: C input channels → D_timbre features."""

    def __init__(self, in_channels: int, hidden: int = 32, d_timbre: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_timbre),
            nn.LayerNorm(d_timbre),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, K) → (B, T, K, C)
        x = x.permute(0, 2, 3, 1)
        x = self.net(x)
        return x  # (B, T, K, D_timbre)


class FrequencyAxisTransformer(nn.Module):
    """Per-frame attention over the pitch axis.

    For each time step, a small Transformer encoder treats the K pitch
    bins as a sequence and lets them exchange information. This makes
    harmonic relationships (e.g. fundamental ↔ 2nd harmonic) directly
    learnable instead of relying on the wider Conv2D receptive field.
    """

    def __init__(
        self,
        d_timbre: int = 32,
        num_pitch_bins: int = 360,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.bin_pe = nn.Embedding(num_pitch_bins, d_timbre)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_timbre,
            nhead=num_heads,
            dim_feedforward=d_timbre * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.tfm = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, K, D)
        B, T, K, D = x.shape
        bin_idx = torch.arange(K, device=x.device)
        x = x + self.bin_pe(bin_idx)  # broadcast to (B, T, K, D)
        x = x.reshape(B * T, K, D)
        x = self.tfm(x)
        return x.reshape(B, T, K, D)


class PitchAxisPooling(nn.Module):
    """Aggregate the K pitch bins into a d_model frame embedding.

    Implemented as a single learnable Linear over the flattened (K * D)
    dimension. Cheap and expressive enough for K=360.
    """

    def __init__(self, d_timbre: int, num_pitch_bins: int, d_model: int = 256):
        super().__init__()
        self.proj = nn.Linear(num_pitch_bins * d_timbre, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, K, D) → (B, T, K*D) → (B, T, d_model)
        B, T, K, D = x.shape
        x = x.reshape(B, T, K * D)
        x = self.proj(x)
        return self.norm(x)


class PitchTimbreEncoder(nn.Module):
    """Drop-in replacement for HCQTPreNet that emits (B, T, d_model)."""

    def __init__(
        self,
        n_input_channels: int = 4,
        d_timbre: int = 32,
        num_pitch_bins: int = 360,
        d_model: int = 256,
        freq_attn_heads: int = 4,
        freq_attn_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cell_fusion = CellFusionMLP(
            in_channels=n_input_channels,
            hidden=32,
            d_timbre=d_timbre,
        )
        self.freq_attn = FrequencyAxisTransformer(
            d_timbre=d_timbre,
            num_pitch_bins=num_pitch_bins,
            num_heads=freq_attn_heads,
            num_layers=freq_attn_layers,
            dropout=dropout,
        )
        self.pitch_pool = PitchAxisPooling(
            d_timbre=d_timbre,
            num_pitch_bins=num_pitch_bins,
            d_model=d_model,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, K)
        x = self.cell_fusion(x)        # (B, T, K, D)
        x = self.freq_attn(x)           # (B, T, K, D)
        x = self.pitch_pool(x)          # (B, T, d_model)
        return x

    def representation_3d(self, x: torch.Tensor) -> torch.Tensor:
        """Expose the post-frequency-attention 3-D tensor (T, K, D).

        Useful for ablations and visualisations that want to inspect the
        intermediate timbre map before pooling.
        """
        x = self.cell_fusion(x)
        x = self.freq_attn(x)
        return x  # (B, T, K, D)


class VoiceHead(nn.Module):
    """Per-slot output head.

    Produces V_max × (K+1 + 1 + D) outputs from a (B, T, conformer_dim) tensor:
      - pitch_logits:    (B, T, V_max, K+1)
      - voicing_logits:  (B, T, V_max)
      - timbre_emb:      (B, T, V_max, D)  (L2-normalized)
    """

    def __init__(
        self,
        conformer_dim: int,
        v_max: int,
        num_bins: int,
        timbre_dim: int = 64,
        dropout: float = 0.1,
        dual_head: bool = False,
    ):
        super().__init__()
        self.v_max = v_max
        self.num_bins = num_bins
        self.timbre_dim = timbre_dim
        self.k_plus_one = num_bins + 1  # +1 for "inactive"
        self.dual_head = dual_head

        out_per_slot = self.k_plus_one + 1 + timbre_dim
        self.proj = nn.Sequential(
            nn.Linear(conformer_dim, conformer_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(conformer_dim, v_max * out_per_slot),
        )

        if dual_head:
            # Two specialized projection heads on top of the shared timbre stream.
            # Each maps the base timbre embedding to a separate, L2-normalised
            # space so that voice-type and singer-level SBCL can be optimised
            # without collapsing onto a single representation.
            self.proj_voice = nn.Sequential(
                nn.Linear(timbre_dim, timbre_dim),
                nn.GELU(),
                nn.Linear(timbre_dim, timbre_dim),
            )
            self.proj_singer = nn.Sequential(
                nn.Linear(timbre_dim, timbre_dim),
                nn.GELU(),
                nn.Linear(timbre_dim, timbre_dim),
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (B, T, conformer_dim)
        Returns:
            pitch_logits: (B, T, V_max, K+1)
            voicing_logits: (B, T, V_max)
            timbre_emb: (B, T, V_max, D), L2-normalized
            (when dual_head)
            timbre_voice:  (B, T, V_max, D), L2-normalized
            timbre_singer: (B, T, V_max, D), L2-normalized
        """
        B, T, _ = x.shape
        out_per_slot = self.k_plus_one + 1 + self.timbre_dim
        h = self.proj(x).view(B, T, self.v_max, out_per_slot)

        pitch = h[..., : self.k_plus_one]                                         # (B, T, V, K+1)
        voicing = h[..., self.k_plus_one]                                          # (B, T, V)
        if self.timbre_dim == 0:
            # Ablation (C): no embedding head. The slot pool still predicts pitch
            # and voicing, but no timbre stream is produced. A zero placeholder
            # keeps downstream shapes valid; timbre losses must be disabled.
            timbre = torch.zeros(B, T, self.v_max, 1,
                                 device=h.device, dtype=h.dtype)
        else:
            timbre = h[..., self.k_plus_one + 1 :]                                 # (B, T, V, D)
            timbre = F.normalize(timbre, p=2.0, dim=-1, eps=1e-8)
        out = {
            "pitch_logits": pitch,
            "voicing_logits": voicing,
            "timbre_emb": timbre,
        }
        if self.dual_head:
            tv = self.proj_voice(timbre)
            ts = self.proj_singer(timbre)
            out["timbre_voice"] = F.normalize(tv, p=2.0, dim=-1, eps=1e-8)
            out["timbre_singer"] = F.normalize(ts, p=2.0, dim=-1, eps=1e-8)
        return out


class ConformerVoiceMPE(nn.Module):
    """Voice-separated MPE model.

    Same input pipeline as ConformerMPE (HCQT/multi-scale STFT) but with
    V_max-slot output heads producing pitch, voicing, and timbre embeddings.
    """

    def __init__(
        self,
        # Voice slots
        v_max: int = 5,
        timbre_dim: int = 64,
        # Feature dimensions
        n_mels: int = 128,
        # Conformer
        conformer_dim: int = 256,
        num_heads: int = 4,
        ffn_dim: int = 1024,
        num_layers: int = 12,
        depthwise_conv_kernel_size: int = 31,
        conformer_dropout: float = 0.1,
        # Output
        num_bins: int = 360,
        # Input mode
        input_mode: str = "hcqt",  # "hcqt" or "mel"
        n_harmonics: int = 6,
        # Optional input adapter: per-channel BN + 1x1 channel-mixing conv
        # Helps when input channels have very different scales (e.g. log-mag
        # vs phase-derivative). When enabled, the HCQT pre-net consumes
        # `input_adapter_channels` channels instead of `n_harmonics`.
        use_input_adapter: bool = False,
        input_adapter_channels: int = 16,
        # Optional Pitch-Timbre Encoder front-end. When enabled, replaces
        # the HCQTPreNet entirely with a 3-D (T, K, D) representation
        # built from per-cell mag/phase fusion + frequency-axis attention
        # + learned pitch-axis pooling.
        use_pte: bool = False,
        pte_d_timbre: int = 32,
        pte_freq_attn_heads: int = 4,
        pte_freq_attn_layers: int = 2,
        # Positional encoding
        max_seq_len: int = 8192,
        pos_dropout: float = 0.1,
        pe_type: str = "rope",
        # Dual projection heads for hierarchical SBCL
        dual_head: bool = False,
    ):
        super().__init__()
        self.v_max = v_max
        self.timbre_dim = timbre_dim
        self.num_bins = num_bins
        self.dual_head = dual_head
        self.conformer_dim = conformer_dim
        self.input_mode = input_mode

        # Optional input adapter (per-channel BN + 1x1 channel mix)
        self.input_adapter = None
        prenet_in_channels = n_harmonics
        if use_input_adapter and (input_mode.startswith("hcqt") or "concat" in input_mode):
            self.input_adapter = nn.Sequential(
                nn.BatchNorm2d(n_harmonics),
                nn.Conv2d(n_harmonics, input_adapter_channels, kernel_size=1),
            )
            prenet_in_channels = input_adapter_channels

        # Front-end: PTE (Pitch-Timbre Encoder) or HCQTPreNet
        self.use_pte = use_pte
        if use_pte and (input_mode.startswith("hcqt") or "concat" in input_mode):
            self.input_proj = PitchTimbreEncoder(
                n_input_channels=prenet_in_channels,
                d_timbre=pte_d_timbre,
                num_pitch_bins=num_bins,
                d_model=conformer_dim,
                freq_attn_heads=pte_freq_attn_heads,
                freq_attn_layers=pte_freq_attn_layers,
                dropout=conformer_dropout,
            )
        elif input_mode.startswith("hcqt") or "concat" in input_mode:
            self.input_proj = HCQTPreNet(
                n_harmonics=prenet_in_channels,
                n_freq_bins=num_bins,
                d_model=conformer_dim,
            )
        else:
            self.input_proj = nn.Sequential(
                nn.Linear(n_mels, conformer_dim),
                nn.LayerNorm(conformer_dim),
                nn.Dropout(pos_dropout),
            )

        # Positional encoding + Conformer
        self.pe_type = pe_type
        if pe_type == "rope":
            self.pos_enc = nn.Dropout(pos_dropout)
            self.conformer = ConformerEncoderRoPE(
                d_model=conformer_dim,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                num_layers=num_layers,
                depthwise_conv_kernel_size=depthwise_conv_kernel_size,
                dropout=conformer_dropout,
                max_len=max_seq_len,
            )
        elif pe_type == "learnable":
            self.pos_enc = LearnablePositionalEncoding(
                d_model=conformer_dim, max_len=max_seq_len, dropout=pos_dropout,
            )
            self.conformer = Conformer(
                input_dim=conformer_dim, num_heads=num_heads, ffn_dim=ffn_dim,
                num_layers=num_layers, depthwise_conv_kernel_size=depthwise_conv_kernel_size,
                dropout=conformer_dropout, use_group_norm=False, convolution_first=False,
            )
        else:  # sinusoidal
            self.pos_enc = SinusoidalPositionalEncoding(
                d_model=conformer_dim, max_len=max_seq_len, dropout=pos_dropout,
            )
            self.conformer = Conformer(
                input_dim=conformer_dim, num_heads=num_heads, ffn_dim=ffn_dim,
                num_layers=num_layers, depthwise_conv_kernel_size=depthwise_conv_kernel_size,
                dropout=conformer_dropout, use_group_norm=False, convolution_first=False,
            )

        # Voice-separated output head
        self.head = VoiceHead(
            conformer_dim=conformer_dim,
            v_max=v_max,
            num_bins=num_bins,
            timbre_dim=timbre_dim,
            dropout=conformer_dropout,
            dual_head=dual_head,
        )

    def _maybe_adapt_input(self, features: torch.Tensor) -> torch.Tensor:
        if self.input_adapter is not None and features.dim() == 4:
            return self.input_adapter(features)
        return features

    def encode(
        self,
        features: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the front-end + Conformer and return the (B, T, conformer_dim)
        encoder output *before* the slot head. Used by the separation mask head."""
        features = self._maybe_adapt_input(features)
        x = self.input_proj(features)                  # (B, T, conformer_dim)
        B, T, _ = x.shape
        x = self.pos_enc(x)
        if lengths is None:
            lengths = torch.full((B,), T, dtype=torch.long, device=x.device)
        x, _ = self.conformer(x, lengths)              # (B, T, conformer_dim)
        return x

    def forward(
        self,
        features: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        return_encoded: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            features: (B, T, n_mels) for mel mode or (B, H, T, F) for hcqt mode.
            lengths: (B,) valid frame counts. None → all frames valid.
            return_encoded: if True, also return the encoder output under "encoded".
        Returns:
            dict with:
                pitch_logits:   (B, T, V_max, K+1)
                voicing_logits: (B, T, V_max)
                timbre_emb:     (B, T, V_max, D)
        """
        x = self.encode(features, lengths)             # (B, T, conformer_dim)
        out = self.head(x)
        if return_encoded:
            out["encoded"] = x
        return out

    @torch.no_grad()
    def predict(
        self,
        features: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Inference with sigmoid/softmax applied."""
        out = self.forward(features, lengths)
        return {
            "pitch_probs": torch.softmax(out["pitch_logits"], dim=-1),
            "voicing_probs": torch.sigmoid(out["voicing_logits"]),
            "timbre_emb": out["timbre_emb"],
        }


# ---------------------------------------------------------------- input features (research code, unchanged)

def _inv_softplus(y: float) -> float:
    """x such that softplus(x) == y, so a positive default can be stored raw."""
    return float(np.log(np.expm1(y)))


class HarmonicSTFT(nn.Module):
    """Harmonic STFT: compute STFT once, index harmonics via lookup.

    For each pitch bin k with frequency f_k, we look up the STFT
    magnitude at f_k, 2*f_k, 3*f_k, ... (and sub-harmonic 0.5*f_k).
    This gives explicit harmonic channels at near-zero extra cost.

    Output shape: (B, n_harmonics, T, n_pitch_bins).
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft: int = 8192,
        hop_length: int = 256,
        win_length: int = None,
        harmonics: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0),
        n_pitch_bins: int = NUM_BINS,
        f_ref: float = F_REF,
        cents_per_bin: int = CENTS_PER_BIN,
        derotate: bool = False,
        coh_win: int = 16,   # 93 ms at hop 256, the window rps_separability.py used
        compression: str = "log1p",
    ):
        super().__init__()
        # Every run in the paper uses log1p; the others exist so the choice of
        # compression can be ablated without touching anything else. Only the
        # learnable modes create parameters, so the default stays a pure buffer
        # module and nothing about the existing runs changes.
        self.compression = compression
        self.band_mask = None
        n_oct = max(1, n_pitch_bins // 60)
        if compression == "learn_global":
            # log(1 + a|X|) / log(1 + a), so a = 1 reproduces log1p up to the
            # constant divisor; starting there makes the learned value readable
            # as how far the fixed choice sat from the one the task wants
            self._log_a = nn.Parameter(torch.full((1,), _inv_softplus(1.0)))
        elif compression == "learn_octave":
            self._log_a = nn.Parameter(torch.full((n_oct,), _inv_softplus(1.0)))
        elif compression == "pcen":
            # softplus-parameterised so every value stays positive; the
            # initialisation is the librosa default rather than anything tuned
            self._pcen_raw = nn.ParameterDict({
                "s":     nn.Parameter(torch.tensor(_inv_softplus(0.025))),
                "alpha": nn.Parameter(torch.tensor(_inv_softplus(0.98))),
                "delta": nn.Parameter(torch.tensor(_inv_softplus(2.0))),
                "r":     nn.Parameter(torch.tensor(_inv_softplus(0.5))),
            })
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.n_harmonics = len(harmonics)

        # Pre-compute STFT bin indices for each (harmonic, pitch_bin) pair
        bin_freqs = f_ref * (2.0 ** (np.arange(n_pitch_bins) * cents_per_bin / 1200.0))
        freq_res = sample_rate / n_fft
        indices = []
        for h in harmonics:
            stft_bins = np.round(bin_freqs * h / freq_res).astype(np.int64)
            stft_bins = np.clip(stft_bins, 0, n_fft // 2)
            indices.append(stft_bins)
        self.register_buffer(
            "freq_indices", torch.tensor(np.stack(indices), dtype=torch.long)
        )  # (n_harmonics, n_pitch_bins)

        self.register_buffer(
            "window", torch.hann_window(self.win_length)
        )
        # Expected phase advance per hop at each gathered bin centre. For pitch bin p
        # gathered from STFT bin k_p = f_p*N/sr, the advance 2*pi*k_p*H/N reduces to
        # 2*pi*f_p*H/sr -- the window length cancels, so this depends only on the bin
        # centre and the hop.
        adv = 2.0 * np.pi * (bin_freqs[None, :] * np.array(harmonics)[:, None]) \
            * hop_length / sample_rate
        self.register_buffer(
            "expected_advance", torch.tensor(adv, dtype=torch.float32)
        )  # (n_harmonics, n_pitch_bins)

        # Frame-origin correction. torch.stft references phase to the frame *start*,
        # while a symmetric window's DTFT is real only about the frame *centre*, which
        # torch places at n_fft/2 whatever the window length. The raw phase therefore
        # carries +2*pi*k*(n_fft/2)/n_fft = pi*k. That term cancels in a frame-to-frame
        # difference, so dphase/if_dev never saw it, but it survives in psi_h as
        # pi*(k_h - h*k_1): a 0-or-pi sign flip that varies pseudo-randomly along the
        # pitch axis and, under vibrato, along time as k_h moves. Zero-padding does not
        # remove it -- the rounding residue is at most 1/(2N) while the term scales
        # with N -- but subtracting it is exact and free.
        self.derotate = bool(derotate)
        self.coh_win = int(coh_win)
        self.register_buffer(
            "phase_offset",
            # pi*k is equal to 0 or pi modulo 2*pi; storing the parity keeps float32
            # exact instead of carrying a value up to pi*(n_fft/2).
            torch.tensor(np.pi * (np.stack(indices) % 2), dtype=torch.float32),
        )  # (n_harmonics, n_pitch_bins)

        # psi_h is defined against the fundamental. For a rational ratio r = p/q the
        # well-defined form is wrap(q*phi_r - p*phi_1); q != 1 only for sub-harmonics
        # such as r = 0.5, where wrap(0.5*phi) would otherwise be two-valued.
        from fractions import Fraction
        try:
            fund = list(harmonics).index(1.0)
        except ValueError:
            fund = None
        self.fund_idx = fund
        rel, num, den = [], [], []
        for i, r in enumerate(harmonics):
            if i == fund:
                continue
            fr = Fraction(float(r)).limit_denominator(8)
            rel.append(i)
            num.append(float(fr.numerator))
            den.append(float(fr.denominator))
        self.register_buffer("rps_idx", torch.tensor(rel, dtype=torch.long))
        self.register_buffer("rps_num", torch.tensor(num, dtype=torch.float32))
        self.register_buffer("rps_den", torch.tensor(den, dtype=torch.float32))
        self.n_rel = len(rel)

        self.use_phase = False   # kept for callers that set it directly
        # "none"    magnitude only
        # "dphase"  wrapped frame-to-frame phase difference (what use_phase did)
        # "complex" compressed real/imag pair instead of magnitude (Cartesian baseline)
        # "if_dev"  the same, with the expected advance subtracted *before* wrapping,
        #           which is the instantaneous-frequency deviation the comment above
        #           use_phase always claimed. Output scaling is identical to dphase so
        #           the two differ in exactly one operation.
        # "rps"     magnitude plus inter-harmonic relative phase as (cos, sin) pairs:
        #           psi_h = wrap(phi(t, h*f_k) - h*phi(t, f_k)). Known in the speech
        #           literature as Relative Phase Shift; absolute phase drops out, so the
        #           feature is invariant to a time shift of the mixture.
        # "rps_if"  magnitude + if_dev + rps, i.e. both phase axes at once.
        self.phase_mode = "none"

    @staticmethod
    def out_channels(harmonics, phase_mode: str = "none", use_phase: bool = False) -> int:
        """Channel count of forward() for a given harmonic set and phase mode."""
        H = len(harmonics)
        n_rel = H - (1 if 1.0 in tuple(harmonics) else 0)
        mode = phase_mode
        if mode == "none" and use_phase:
            mode = "dphase"
        if mode in ("dphase", "if_dev", "complex"):
            return 2 * H
        if mode == "rps":
            return H + 2 * n_rel
        if mode == "rps_if":
            return 2 * H + 2 * n_rel
        if mode == "if_dev_only":
            # Phase channels alone, magnitude dropped. This measures whether the IF
            # deviation carries information independently, or is only readable
            # alongside the magnitude it is redundant with.
            return H
        if mode == "rps_coh":
            # magnitudes, then [R, Re, Im, Rd] per relative harmonic: exactly the
            # four features scripts/rps_separability.py fed its logistic probe.
            return H + 4 * n_rel
        return H

    def _gathered_phase(self, spec: torch.Tensor) -> torch.Tensor:
        """Phase at the gathered bins, (B, H, F, T), optionally window-centre referenced."""
        ph = spec.angle()[:, self.freq_indices, :]
        if self.derotate:
            ph = ph + self.phase_offset.unsqueeze(0).unsqueeze(-1)
        return ph

    def _sliding_circmean(self, ang: torch.Tensor):
        """(B, R, F, T) wrapped angles -> (Re, Im) of the sliding circular mean.

        `rps_separability.py` averaged exp(i*psi) over non-overlapping 16-frame
        windows; the probe's AUC of 0.90 came from |that mean| and its components.
        Here the window slides so every frame carries a value, which is what an
        input channel needs. Edge frames divide by the real count, not the padded
        one, so they are means over a shorter window rather than damped.
        """
        W = self.coh_win
        zr, zi = torch.cos(ang), torch.sin(ang)
        B, R, Fb, T = zr.shape

        def box(x):
            y = x.reshape(B * R * Fb, 1, T)
            y = torch.nn.functional.avg_pool1d(
                y, kernel_size=W, stride=1, padding=W // 2, count_include_pad=False)
            return y[..., :T].reshape(B, R, Fb, T)

        return box(zr), box(zi)

    def _pcen(self, x: torch.Tensor) -> torch.Tensor:
        """Per-channel energy normalisation over the time axis.

        M is a one-pole smoother run along time, and the output divides each
        frame by that running level before compressing it, so a channel that is
        loud throughout is pulled down while a transient is not. All four
        parameters are learned; softplus keeps them positive.
        """
        import torchaudio
        P = {k: torch.nn.functional.softplus(v) + 1e-6
             for k, v in self._pcen_raw.items()}
        s_ = P["s"].clamp(1e-4, 1.0)
        B, H, F, T = x.shape
        flat = x.reshape(-1, T)
        # M[t] = (1-s) M[t-1] + s x[t]
        b_coef = torch.stack([s_, torch.zeros_like(s_)])
        a_coef = torch.stack([torch.ones_like(s_), s_ - 1.0])
        M = torchaudio.functional.lfilter(flat, a_coef, b_coef, clamp=False)
        M = M.reshape(B, H, F, T)
        smooth = (1e-6 + M) ** P["alpha"]
        return (x / smooth + P["delta"]) ** P["r"] - P["delta"] ** P["r"]

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: (B, num_samples) raw waveform.
        Returns:
            (B, C, T, n_pitch_bins); C is given by out_channels().
        """
        spec = torch.stft(
            audio, self.n_fft, self.hop_length,
            win_length=self.win_length,
            window=self.window, return_complex=True,
        )
        mag = spec.abs()  # (B, n_fft//2+1, T)
        picked = mag[:, self.freq_indices, :]              # (B, H, F, T)
        if self.compression == "db":
            # 20 log10|X|, floored 80 dB under the peak as librosa plots it, then
            # shifted so that the floor rather than the peak sits at zero
            d = 20.0 * torch.log10(picked.clamp_min(1e-5))
            floor = d.amax() - 80.0
            hcqt = torch.clamp(d, min=floor) - floor
        elif self.compression == "none":
            hcqt = picked
        elif self.compression in ("learn_global", "learn_octave"):
            a = torch.nn.functional.softplus(self._log_a) + 1e-4
            if self.compression == "learn_octave":
                # one strength per octave, held constant inside it
                a = a.repeat_interleave(picked.shape[2] // a.numel())
                a = a[: picked.shape[2]].view(1, 1, -1, 1)
            hcqt = torch.log1p(a * picked) / torch.log1p(a)
        elif self.compression == "pcen":
            hcqt = self._pcen(picked)
        elif self.compression == "localnorm":
            L = torch.log1p(picked)
            # frequency-local mean over roughly a minor third, so what survives
            # is how far a bin stands above its own neighbourhood
            k = 15
            m = torch.nn.functional.avg_pool1d(
                L.reshape(-1, 1, L.shape[2]).transpose(1, 2).squeeze(-1).unsqueeze(1)
                if False else L.permute(0, 1, 3, 2).reshape(-1, 1, L.shape[2]),
                kernel_size=k, stride=1, padding=k // 2, count_include_pad=False)
            m = m.reshape(L.shape[0], L.shape[1], L.shape[3], L.shape[2]).permute(0, 1, 3, 2)
            hcqt = L - m
        else:
            hcqt = torch.log1p(picked)
        out = hcqt.permute(0, 1, 3, 2)  # (B, H, T, F)
        if self.band_mask is not None:
            # zero the bins above a cut frequency while keeping the tensor
            # width, so band extent varies with bin count and model width held
            out = out * self.band_mask

        mode = self.phase_mode
        if mode == "none" and self.use_phase:
            mode = "dphase"
        if mode == "complex":
            # Power-law compressed real/imaginary pair, the parameterisation
            # TF-GridNet and BSRNN use. Same axis and same channel count as
            # mag+if_dev, so the comparison isolates the parameterisation rather
            # than the amount of information or the input size.
            comp = spec[:, self.freq_indices, :]                 # (B, H, F, T)
            c = comp.abs().clamp_min(1e-8) ** 0.3
            ang = self._gathered_phase(spec)
            re = (c * torch.cos(ang)).permute(0, 1, 3, 2)
            im = (c * torch.sin(ang)).permute(0, 1, 3, 2)
            return torch.cat([re, im], dim=1)                    # (B, 2H, T, F)
        if mode in ("rps", "rps_if", "rps_coh"):
            if self.fund_idx is None:
                raise ValueError(f"phase_mode={mode!r} needs 1.0 in `harmonics`")
            ph = self._gathered_phase(spec)                       # (B, H, F, T)
            phi1 = ph[:, self.fund_idx]                           # (B, F, T)
            q = self.rps_den.view(1, -1, 1, 1)
            p = self.rps_num.view(1, -1, 1, 1)
            psi = q * ph[:, self.rps_idx] - p * phi1.unsqueeze(1)  # (B, n_rel, F, T)
            psi = torch.remainder(psi + np.pi, 2 * np.pi) - np.pi
            if mode == "rps_coh":
                # The probe's statistic: temporal coherence of psi_h, per harmonic.
                # Aggregating over h instead would measure whether the relative
                # phases line up across harmonics, which is a waveform-shape
                # property and not harmonicity -- psi_h is constant in time for a
                # true F0 whatever its value, and drifts for a wrong candidate.
                zr, zi = self._sliding_circmean(psi)
                Rr = torch.sqrt(zr * zr + zi * zi + 1e-12)
                dpsi = torch.remainder(psi[..., 1:] - psi[..., :-1] + np.pi,
                                       2 * np.pi) - np.pi
                dpsi = torch.nn.functional.pad(dpsi, (1, 0))
                dzr, dzi = self._sliding_circmean(dpsi)
                Rd = torch.sqrt(dzr * dzr + dzi * dzi + 1e-12)
                return torch.cat([out] + [t.permute(0, 1, 3, 2)
                                          for t in (Rr, zr, zi, Rd)], dim=1)
            chans = [out,
                     torch.cos(psi).permute(0, 1, 3, 2),
                     torch.sin(psi).permute(0, 1, 3, 2)]
            if mode == "rps_if":
                phase = spec.angle()
                d = torch.diff(phase, dim=-1)
                d = torch.nn.functional.pad(d, (1, 0))[:, self.freq_indices, :]
                d = d - self.expected_advance.unsqueeze(0).unsqueeze(-1)
                d = torch.remainder(d + np.pi, 2 * np.pi) - np.pi
                chans.insert(1, (d / np.pi).permute(0, 1, 3, 2))
            return torch.cat(chans, dim=1)

        if mode != "none":
            phase = spec.angle()                       # (B, n_fft//2+1, T)
            dphase = torch.diff(phase, dim=-1)         # (B, n_fft//2+1, T-1)
            dphase = torch.nn.functional.pad(dphase, (1, 0))
            d = dphase[:, self.freq_indices, :]        # (B, H, F, T)
            if mode in ("if_dev", "if_dev_only"):
                # Subtract *before* wrapping. Wrapping the raw difference first and
                # subtracting after is a different quantity, and it is what the
                # original use_phase path computed.
                d = d - self.expected_advance.unsqueeze(0).unsqueeze(-1)
            d = torch.remainder(d + np.pi, 2 * np.pi) - np.pi
            if_feat = (d / np.pi).permute(0, 1, 3, 2)  # (B, H, T, F), in [-1, 1]
            if mode == "if_dev_only":
                return if_feat                         # (B, H, T, F), magnitude dropped
            out = torch.cat([out, if_feat], dim=1)     # (B, 2*H, T, F)

        return out





def build_features(cfg: dict) -> HarmonicSTFT:
    """The linear-bin STFT front end of a checkpoint config (cfg["data"], cfg["features"], cfg["model"])."""
    fc, mc, sr = cfg["features"], cfg["model"], int(cfg["data"]["sample_rate"])
    n_fft, hop = int(fc.get("n_fft", 2048)), int(fc["hop_length"])
    harmonics = tuple(fc.get("harmonics", [1.0]))
    in_bins = int(fc.get("input_bins", mc["num_bins"]))
    feat = HarmonicSTFT(sample_rate=sr, n_fft=n_fft, hop_length=hop, win_length=fc.get("win_length"),
                        harmonics=harmonics, n_pitch_bins=in_bins, compression=fc.get("compression", "log1p"))
    if not fc.get("linear_bins", False):
        raise ValueError("this loader supports the linear-bin M0TET checkpoints")
    base = np.arange(in_bins) + int(fc.get("linear_bins_from", 0))
    feat.freq_indices = torch.tensor(np.stack([np.clip(np.round(h * base).astype(int), 0, n_fft // 2)
                                               for h in harmonics]), dtype=torch.long)
    k = feat.freq_indices
    feat.expected_advance = 2.0 * np.pi * k.float() * hop / n_fft
    feat.phase_offset = np.pi * (k % 2).float()
    feat.use_phase = bool(fc.get("use_phase", False))
    feat.phase_mode = fc.get("phase_mode", "none")
    return feat


def build_network(cfg: dict) -> ConformerVoiceMPE:
    fc, mc = cfg["features"], cfg["model"]
    n_in = HarmonicSTFT.out_channels(tuple(fc.get("harmonics", [1.0])), str(fc.get("phase_mode", "none")),
                                     bool(fc.get("use_phase", False)))
    return ConformerVoiceMPE(v_max=mc["v_max"], timbre_dim=mc["timbre_dim"], n_mels=fc.get("n_mels", 128),
                             conformer_dim=mc["conformer_dim"], num_heads=mc["num_heads"], ffn_dim=mc["ffn_dim"],
                             num_layers=mc["num_layers"], depthwise_conv_kernel_size=mc["depthwise_conv_kernel_size"],
                             conformer_dropout=mc["conformer_dropout"], num_bins=mc["num_bins"],
                             input_mode=mc["input_mode"], n_harmonics=n_in, max_seq_len=mc["max_seq_len"],
                             pos_dropout=mc["pos_dropout"], pe_type=mc["pe_type"], dual_head=bool(mc.get("dual_head", False)))

