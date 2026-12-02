"""VESPA separation head: harmonic-comb prior from the transcriber's F0 + learned per-slot STFT mask.
Copied from the research code (mpe/sep.py)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .network import CENTS_PER_BIN, F_REF, NUM_BINS

BIN_FREQS = F_REF * (2.0 ** (np.arange(NUM_BINS, dtype=np.float64) * CENTS_PER_BIN / 1200.0))
INACTIVE_BIN = NUM_BINS
EPS = 1e-8


def harmonic_prior(
    f0_hz: torch.Tensor,        # (B, V, T)  per-slot F0 in Hz (0 = unvoiced)
    freqs: torch.Tensor,        # (Flin,)    linear STFT bin centre freqs (Hz)
    n_harm: int = 20,
    sigma_rel: float = 0.03,
    sigma_min: float = 30.0,
) -> torch.Tensor:
    """Soft harmonic comb energy map. Returns (B, V, T, Flin), non-negative."""
    B, V, T = f0_hz.shape
    Flin = freqs.shape[0]
    M = f0_hz.new_zeros(B, V, T, Flin)
    voiced = (f0_hz > 0).float()                       # (B, V, T)
    fr = freqs.view(1, 1, 1, Flin)
    for h in range(1, n_harm + 1):
        center = (h * f0_hz).unsqueeze(-1)             # (B, V, T, 1)
        sigma = torch.clamp(sigma_rel * center, min=sigma_min)
        M = M + torch.exp(-0.5 * ((fr - center) / sigma) ** 2)
    return M * voiced.unsqueeze(-1)


def predicted_f0_hz(pitch_probs: torch.Tensor, voicing_probs: torch.Tensor,
                    thr: float = 0.5) -> torch.Tensor:
    """(B,T,V,K+1),(B,T,V) -> (B,V,T) F0 in Hz (0 = unvoiced/inactive)."""
    device = pitch_probs.device
    pbin = pitch_probs.argmax(-1)                      # (B, T, V)
    active = (voicing_probs > thr) & (pbin != INACTIVE_BIN)
    binf = torch.as_tensor(BIN_FREQS, device=device, dtype=torch.float32)
    f0 = torch.where(active, binf[pbin.clamp(max=NUM_BINS - 1)],
                     torch.zeros((), device=device))
    return f0.permute(0, 2, 1).contiguous()            # (B, V, T)



class SepMaskHead(nn.Module):
    """Per-slot soft mask over the linear STFT, biased by a harmonic-prior log term.

        mask_v(t,f) = sigmoid( g_v(t,f) + prior_scale * log(M_harm_v(t,f) + eps) )

    `g` is learned from the encoder output; the prior bias gives a strong analytic
    starting point so the head learns a residual refinement.
    """

    def __init__(self, conformer_dim: int, v_max: int, n_freq_lin: int,
                 hidden: int = 512, dropout: float = 0.1, use_prior: bool = True,
                 mask_type: str = "mag", temporal: str = "none", n_temporal: int = 2,
                 slot_norm: str = "none", timbre_dim: int = 0):
        super().__init__()
        assert mask_type in ("mag", "complex", "polar")
        assert temporal in ("none", "lstm", "conv")
        assert slot_norm in ("none", "softmax")
        # slot_norm="softmax": masks compete across slots (sum to 1 over V per t,f),
        # a soft mixture-consistency constraint; "none" = independent sigmoids.
        self.slot_norm = slot_norm
        self.v_max = v_max
        self.n_freq_lin = n_freq_lin
        # polar = magnitude (sigmoid, prior-biased) * learned phase rotation
        self.use_prior = use_prior and mask_type in ("mag", "polar")
        self.mask_type = mask_type
        # separation-specific temporal modeling over encoder features (the frozen
        # base is pitch-trained, so its temporal context is not separation-optimal);
        # residual so the prior-biased mask still dominates at init. Output stays a
        # magnitude mask -> artifact-light (unlike a complex-residual refiner).
        self.temporal = temporal
        if temporal == "lstm":
            self.tnet = nn.LSTM(conformer_dim, conformer_dim // 2, n_temporal,
                                batch_first=True, bidirectional=True, dropout=dropout if n_temporal > 1 else 0.0)
            self.tnorm = nn.LayerNorm(conformer_dim)
        elif temporal == "conv":
            layers = []
            for i in range(n_temporal):
                d = 2 ** i
                layers += [nn.Conv1d(conformer_dim, conformer_dim, 3, padding=d, dilation=d), nn.GELU()]
            self.tnet = nn.Sequential(*layers)
            self.tnorm = nn.LayerNorm(conformer_dim)
        out_mult = 2 if mask_type in ("complex", "polar") else 1
        # timbre_dim>0: condition each slot's mask on the base's slot timbre embedding
        # via FiLM, then a slot-shared projection (answers "what makes two same-F0
        # slots' masks differ?"). Supported for the magnitude mask only.
        self.timbre_film = timbre_dim > 0
        if self.timbre_film:
            assert mask_type == "mag", "timbre FiLM conditioning supports the magnitude mask only"
            self.film = nn.Linear(timbre_dim, 2 * conformer_dim)
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)  # init gamma=beta=0
            self.proj = nn.Sequential(
                nn.Linear(conformer_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, n_freq_lin),                    # per-slot, weights shared over slots
            )
        else:
            self.proj = nn.Sequential(
                nn.Linear(conformer_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, v_max * n_freq_lin * out_mult),
            )
        # learnable strength of the harmonic-prior bias (init 1.0)
        self.prior_scale = nn.Parameter(torch.ones(1)) if self.use_prior else None

    def _temporal(self, enc):
        if self.temporal == "lstm":
            z, _ = self.tnet(enc)
            return self.tnorm(enc + z)
        if self.temporal == "conv":
            z = self.tnet(enc.transpose(1, 2)).transpose(1, 2)
            return self.tnorm(enc + z)
        return enc

    def forward(self, enc: torch.Tensor, prior: torch.Tensor = None,
                timbre: torch.Tensor = None) -> torch.Tensor:
        """enc: (B,T,C); prior: (B,V,T,Flin) or None (blind, no prior bias);
        timbre: (B,V,Dtimbre) per-slot embedding, required iff timbre_film.
        Returns (B,V,T,Flin): real sigmoid mask in [0,1] (mag) or complex mask (complex)."""
        B, T, _ = enc.shape
        enc = self._temporal(enc)
        if self.mask_type == "complex":
            g = self.proj(enc).view(B, T, self.v_max, self.n_freq_lin, 2)
            g = g.permute(0, 2, 1, 3, 4)                 # (B, V, T, Flin, 2)
            mr, mi = torch.tanh(g[..., 0]), torch.tanh(g[..., 1])  # bound each to [-1,1]
            return torch.complex(mr, mi)
        if self.mask_type == "polar":
            # magnitude (sigmoid, prior-biased) * phase rotation exp(i*phi)
            g = self.proj(enc).view(B, T, self.v_max, self.n_freq_lin, 2)
            g = g.permute(0, 2, 1, 3, 4)                 # (B, V, T, Flin, 2)
            mlog = g[..., 0]
            if self.use_prior and prior is not None:
                mlog = mlog + self.prior_scale * torch.log(prior + EPS)
            mag = torch.sigmoid(mlog)
            phi = torch.tanh(g[..., 1]) * np.pi          # phase delta in [-pi, pi]
            return mag * torch.complex(torch.cos(phi), torch.sin(phi))
        if self.timbre_film:
            assert timbre is not None, "timbre FiLM head requires per-slot timbre embeddings"
            gamma, beta = self.film(timbre).chunk(2, dim=-1)          # (B,V,C) each
            h = enc.unsqueeze(1) * (1.0 + gamma.unsqueeze(2)) + beta.unsqueeze(2)  # (B,V,T,C)
            g = self.proj(h)                                          # (B, V, T, Flin)
        else:
            g = self.proj(enc).view(B, T, self.v_max, self.n_freq_lin)
            g = g.permute(0, 2, 1, 3)                     # (B, V, T, Flin)
        if self.use_prior and prior is not None:
            g = g + self.prior_scale * torch.log(prior + EPS)
        if self.slot_norm == "softmax":
            return torch.softmax(g, dim=1)                # masks compete across slots
        return torch.sigmoid(g)



def apply_masks(mix_stft: torch.Tensor, masks: torch.Tensor,
                n_fft: int, hop: int, win: torch.Tensor, length: int,
                normalize: bool = False) -> torch.Tensor:
    """mix_stft (B,Flin,T) complex; masks (B,V,T,Flin) -> ests (B,V,length).
    normalize=True applies cross-slot Wiener normalization (for analytic/IRM
    energy maps); the learned sigmoid/complex masks are applied directly."""
    if normalize:
        masks = masks / (masks.sum(dim=1, keepdim=True) + EPS)
    B, V, T, Flin = masks.shape
    m = masks.permute(0, 1, 3, 2)                       # (B,V,Flin,T)
    est_stft = m * mix_stft.unsqueeze(1)                # (B,V,Flin,T) complex
    est_stft = est_stft.reshape(B * V, Flin, T)
    ests = torch.istft(est_stft, n_fft=n_fft, hop_length=hop, window=win,
                       center=True, length=length)
    return ests.view(B, V, length)
