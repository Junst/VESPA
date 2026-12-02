"""PQ-STFT front end of the transcriber (two STFT scales, 4096 + 16384, sampled on the 20-cent pitch grid).
Copied from the research code (mpe/features.py, PiecewiseCQHarmonicSTFT)."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .network import CENTS_PER_BIN, F_REF, NUM_BINS


class PiecewiseCQHarmonicSTFT(nn.Module):
    """Piecewise Constant-Q Harmonic STFT.

    Bridges the gap between HarmonicSTFT (one STFT, fast) and HCQT (per-harmonic CQT, slow)
    by using R different STFT window sizes and blending them per-frequency:

        F[h,t,k] = sum_r pi_r(h*f_k) * log(1 + |X_r(t, b_{h,k}^r)|)

    where pi_r is a soft frequency-dependent weight that assigns each target frequency
    to the STFT scale with the most appropriate resolution.

    Design principle: for a 20-cent pitch bin, the required frequency resolution is
    delta_c(f) = f * (2^(c/1200) - 1). We choose the window whose resolution best
    matches this, giving CQT-like adaptive bandwidth with only R STFT computations.

    R=1 reduces to standard HarmonicSTFT.
    R→∞ approaches HCQT/VQT behavior.
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        scales: Tuple[int, ...] = (4096, 8192, 16384),
        hop_length: int = 256,
        harmonics: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0),
        n_pitch_bins: int = NUM_BINS,
        f_ref: float = F_REF,
        cents_per_bin: int = CENTS_PER_BIN,
        blend_mode: str = "optimal",  # "optimal", "soft", or "learned"
        use_phase: bool = False,  # add phase-derivative channels in concat mode
        eff_win: Optional[Tuple[int, ...]] = None,  # per-scale effective window len (<= scale)
        causal: bool = False,  # right-aligned windows, zero future lookahead
        lookahead: Optional[Tuple[int, ...]] = None,  # per-scale future samples (overrides causal)
    ):
        super().__init__()
        self.scales = scales
        self.R = len(scales)
        self.hop_length = hop_length
        self.n_harmonics = len(harmonics)
        self.blend_mode = blend_mode
        self.use_phase = use_phase

        # --- Streaming / latency controls -----------------------------------
        # n_fft stays == scale (so bin<->Hz mapping and freq_indices are valid).
        # eff_win shortens the *analysis window* applied inside the n_fft frame,
        # trading frequency resolution for time resolution / lower latency.
        if eff_win is None:
            eff_win = tuple(scales)
        assert len(eff_win) == self.R, "eff_win must have one entry per scale"
        self.eff_win = tuple(int(min(w, N)) for w, N in zip(eff_win, scales))
        self.causal = bool(causal)
        if lookahead is not None:
            assert len(lookahead) == self.R, "lookahead must have one entry per scale"
            lookahead = tuple(int(l) for l in lookahead)
        self.lookahead = lookahead

        # Pre-compute per-scale frequency indices
        bin_freqs = f_ref * (2.0 ** (np.arange(n_pitch_bins) * cents_per_bin / 1200.0))

        all_indices = []
        all_max_bins = []
        for N in scales:
            freq_res = sample_rate / N
            indices = []
            for h in harmonics:
                stft_bins = np.round(bin_freqs * h / freq_res).astype(np.int64)
                stft_bins = np.clip(stft_bins, 0, N // 2)
                indices.append(stft_bins)
            all_indices.append(np.stack(indices))  # (H, K)
            all_max_bins.append(N // 2 + 1)

        for r, idx in enumerate(all_indices):
            self.register_buffer(f"freq_indices_{r}", torch.tensor(idx, dtype=torch.long))

        # Pre-compute blending weights pi_r(h*f_k)
        # Based on: which scale's resolution best matches the 20-cent bin width?
        c = cents_per_bin
        weights = np.zeros((self.R, len(harmonics), n_pitch_bins), dtype=np.float32)

        for hi, h in enumerate(harmonics):
            for ki in range(n_pitch_bins):
                target_freq = h * bin_freqs[ki]
                # Required resolution: one 20-cent bin width at this frequency
                required_res = target_freq * (2 ** (c / 1200) - 1)

                if blend_mode == "optimal":
                    # Hard assignment: pick the scale whose Δf is closest to required
                    best_r = 0
                    best_ratio = float('inf')
                    for r, N in enumerate(scales):
                        delta_f = sample_rate / N
                        # Ratio: how well does this scale match? (1.0 = perfect)
                        ratio = abs(np.log(delta_f / required_res))
                        if ratio < best_ratio:
                            best_ratio = ratio
                            best_r = r
                    weights[best_r, hi, ki] = 1.0

                elif blend_mode == "soft":
                    # Soft blending: inverse-distance weighting in log-resolution space
                    log_dists = []
                    for r, N in enumerate(scales):
                        delta_f = sample_rate / N
                        log_dists.append(abs(np.log(delta_f / required_res)))
                    log_dists = np.array(log_dists)
                    # Softmax-like: exp(-dist) / sum(exp(-dist))
                    w = np.exp(-3.0 * log_dists)  # temperature=3
                    w /= w.sum()
                    weights[:, hi, ki] = w

        self.register_buffer("blend_weights", torch.tensor(weights))  # (R, H, K)

        # Expected phase advance per hop, 2*pi*f*H/sr. The window length cancels out
        # of 2*pi*k*H/N once k = f*N/sr, so one buffer serves every scale -- which is
        # what makes this correction free in the multi-scale concat path.
        adv = 2.0 * np.pi * (bin_freqs[None, :] * np.array(harmonics)[:, None]) \
            * hop_length / sample_rate
        self.register_buffer("expected_advance", torch.tensor(adv, dtype=torch.float32))
        # "none" | "dphase" (what use_phase did) | "if_dev" (subtract before wrapping)
        self.phase_mode = "none"

        # Windows for each scale (length = effective window, padded to n_fft by stft)
        for r, N in enumerate(scales):
            self.register_buffer(f"window_{r}", torch.hann_window(self.eff_win[r]))

        # For learned mode: make weights trainable
        if blend_mode == "learned":
            self.blend_logits = nn.Parameter(
                torch.zeros(self.R, len(harmonics), n_pitch_bins)
            )

    def _stft(self, audio: torch.Tensor, r: int) -> torch.Tensor:
        """STFT for scale r with optional shortened / causal analysis window.

        n_fft is always ``scales[r]`` so the pre-computed freq_indices stay
        valid. When ``causal``/``lookahead`` are unset this is bit-identical to
        the original ``torch.stft(center=True)`` baseline (with eff_win=scale).

        Returns complex spec of shape (B, n_fft//2+1, T) on the center=True grid.
        """
        N = self.scales[r]
        L = self.eff_win[r]
        hop = self.hop_length
        window = getattr(self, f"window_{r}")  # length L

        if not self.causal and self.lookahead is None:
            # Centered analysis window of length L, zero-padded to N by stft.
            return torch.stft(
                audio, N, hop, win_length=L,
                window=window, return_complex=True, center=True,
            )

        # Asymmetric / causal framing: place the L-length window so its right
        # edge reads at most ``fut`` future samples (fut = lookahead[r] else 0),
        # anchored to the center=True frame grid (frame t -> time t*hop).
        # Implemented via center=False on a padded signal + a length-N window
        # holding hann(L) at the right end (zeros before). This reuses the
        # optimized stft kernel instead of an O(N) unfold blow-up.
        fut = int(self.lookahead[r]) if self.lookahead is not None else 0
        fut = max(0, min(fut, N - 1))
        full_w = F.pad(window, (N - L, 0))          # (N,): [0...0, hann(L)]
        left_pad = (N - 1) - fut
        xpad = F.pad(audio, (left_pad, fut))
        spec = torch.stft(
            xpad, N, hop, win_length=N,
            window=full_w, return_complex=True, center=False,
        )
        n_frames = 1 + audio.shape[-1] // hop
        return spec[:, :, :n_frames]

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Args:
            audio: (B, num_samples) raw waveform.
        Returns:
            (B, n_harmonics, T, n_pitch_bins) log1p harmonic spectrogram.
            If blend_mode="concat" and use_phase=True, channel count is 2*R*H
            (R magnitude + R phase-derivative channels per harmonic).
        """
        # Compute R STFTs with different window sizes (keep complex for phase)
        specs = []
        for r, N in enumerate(self.scales):
            specs.append(self._stft(audio, r))

        # Ensure all have same T
        min_T = min(s.shape[2] for s in specs)
        specs = [s[:, :, :min_T] for s in specs]
        mags = [s.abs() for s in specs]

        if self.blend_mode == "concat":
            # Concatenate all R scales as separate channels
            concat_list = []
            for r in range(self.R):
                indices = getattr(self, f"freq_indices_{r}")  # (H, K)
                indexed_mag = mags[r][:, indices, :]  # (B, H, K, T)
                concat_list.append(torch.log1p(indexed_mag))

                mode = self.phase_mode
                if mode == "none" and self.use_phase:
                    mode = "dphase"
                if mode != "none":
                    phase = specs[r].angle()                                         # (B, n_fft//2+1, T)
                    dphase = torch.diff(phase, dim=-1)                               # (B, n_fft//2+1, T-1)
                    dphase = torch.nn.functional.pad(dphase, (1, 0))                 # restore T
                    d = dphase[:, indices, :]                                        # (B, H, K, T)
                    if mode == "if_dev":
                        # Subtract before wrapping. Wrapping first leaves a per-bin
                        # constant that winds across the grid, and a ConvNeXt sharing
                        # weights along pitch cannot absorb it.
                        d = d - self.expected_advance.unsqueeze(0).unsqueeze(-1)
                    d = torch.remainder(d + np.pi, 2 * np.pi) - np.pi
                    concat_list.append(d / np.pi)                                    # [-1, 1]

            out = torch.cat(concat_list, dim=1)  # (B, R*H[*2], K, T)
            return out.permute(0, 1, 3, 2)        # (B, R*H[*2], T, K)

        # Index and blend (legacy "optimal", "soft", "learned")
        if self.blend_mode == "learned":
            weights = torch.softmax(self.blend_logits, dim=0)
        else:
            weights = self.blend_weights

        B, T = mags[0].shape[0], min_T
        K = weights.shape[2]
        result = torch.zeros(B, self.n_harmonics, K, T,
                             device=audio.device, dtype=audio.dtype)

        for r in range(self.R):
            indices = getattr(self, f"freq_indices_{r}")  # (H, K)
            indexed = mags[r][:, indices, :]              # (B, H, K, T)
            w = weights[r].unsqueeze(0).unsqueeze(-1)     # (1, H, K, 1)
            result += w * indexed

        hcqt = torch.log1p(result)
        return hcqt.permute(0, 1, 3, 2)  # (B, H, T, K)


