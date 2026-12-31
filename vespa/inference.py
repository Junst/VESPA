"""VESPA inference: separate an a cappella mixture into one waveform per singer.

The frozen transcriber (M0TET, PQ-STFT checkpoint) predicts per-slot F0, voicing and a timbre
embedding; each slot's F0 becomes a harmonic-comb prior that biases a learned STFT mask.
Long inputs are processed in segments; slots are linked across segments by their timbre
embeddings (Hungarian on cosine similarity), as in the M0TET package.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torchaudio.functional as AF
import yaml
from scipy.optimize import linear_sum_assignment

from .frontend import PiecewiseCQHarmonicSTFT
from m0tet.network import ConformerVoiceMPE
from m0tet.decode import viterbi_bins
from m0tet.network import NUM_BINS

from .separation import BIN_FREQS, SepMaskHead, apply_masks, harmonic_prior, predicted_f0_hz

DEFAULT_REPO = "solbon1212/vespa"        # separation head
TRANSCRIBER_REPO = "solbon1212/m0tet"     # frozen transcriber: the M0TET PQ-STFT checkpoint (repo root)


def _build_transcriber(cfg: dict):
    fc, mc, sr = cfg["features"], cfg["model"], int(cfg["data"]["sample_rate"])
    use_phase = bool(fc.get("use_phase", False))
    n_in = len(fc["scales"]) * len(fc["harmonics"]) * (2 if use_phase else 1)
    net = ConformerVoiceMPE(v_max=mc["v_max"], timbre_dim=mc["timbre_dim"], n_mels=fc.get("n_mels", 128),
                            conformer_dim=mc["conformer_dim"], num_heads=mc["num_heads"], ffn_dim=mc["ffn_dim"],
                            num_layers=mc["num_layers"], depthwise_conv_kernel_size=mc["depthwise_conv_kernel_size"],
                            conformer_dropout=mc["conformer_dropout"], num_bins=mc["num_bins"],
                            input_mode=mc["input_mode"], n_harmonics=n_in, max_seq_len=mc["max_seq_len"],
                            pos_dropout=mc["pos_dropout"], pe_type=mc["pe_type"])
    feat = PiecewiseCQHarmonicSTFT(sample_rate=sr, scales=tuple(fc["scales"]), hop_length=int(fc["hop_length"]),
                                   harmonics=tuple(fc["harmonics"]), n_pitch_bins=mc["num_bins"],
                                   blend_mode=fc["blend_mode"], use_phase=use_phase)
    return feat, net


class VESPA(nn.Module):
    def __init__(self, cfg: dict, head_cfg: dict, transcriber_sd: Dict[str, torch.Tensor],
                 head_sd: Dict[str, torch.Tensor]):
        super().__init__()
        self.cfg, self.head_cfg = cfg, head_cfg
        self.feat, self.transcriber = _build_transcriber(cfg)
        self.transcriber.load_state_dict(transcriber_sd)
        self.sr, self.hop = int(cfg["data"]["sample_rate"]), int(cfg["features"]["hop_length"])
        self.n_fft = int(head_cfg["n_fft"])
        self.head = SepMaskHead(cfg["model"]["conformer_dim"], cfg["model"]["v_max"], self.n_fft // 2 + 1,
                                hidden=head_cfg["hidden"], use_prior=True, mask_type="mag",
                                temporal=head_cfg["temporal"], n_temporal=head_cfg["n_temporal"])
        self.head.load_state_dict(head_sd)
        self.register_buffer("win", torch.hann_window(self.n_fft), persistent=False)
        self.register_buffer("freqs", torch.linspace(0, self.sr / 2, self.n_fft // 2 + 1), persistent=False)
        self.decoder = "viterbi"   # F0 decoder for the prior: "viterbi" (default) or "argmax" (the paper's numbers)
        self.eval().requires_grad_(False)

    @classmethod
    def from_pretrained(cls, repo_or_dir: str = DEFAULT_REPO, transcriber: str = TRANSCRIBER_REPO,
                        revision: Optional[str] = None, token: Optional[str] = None,
                        device: Union[str, torch.device, None] = None) -> "VESPA":
        """Load the separation head (head/ in `repo_or_dir`) and the M0TET transcriber (root of `transcriber`),
        each from a local folder or a Hugging Face Hub repo."""
        from safetensors.torch import load_file

        def getter(repo):
            root = Path(repo)
            if root.is_dir():
                return lambda f: str(root / f)
            from huggingface_hub import hf_hub_download
            rev = revision if repo == repo_or_dir else None
            try:                                      # the Hub counts downloads by the repo's top-level config.json
                hf_hub_download(repo, "config.json", revision=rev, token=token)
            except Exception:
                pass
            return lambda f: hf_hub_download(repo, f, revision=rev, token=token)

        get_h, get_t = getter(repo_or_dir), getter(transcriber)
        cfg = yaml.safe_load(open(get_t("train_config.yaml")))
        head_cfg = json.load(open(get_h("head/config.json")))
        m = cls(cfg, head_cfg, load_file(get_t("model.safetensors")), load_file(get_h("head/model.safetensors")))
        return m.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def train(self, mode: bool = True):
        return super().train(False)

    @property
    def device(self) -> torch.device:
        return next(self.head.parameters()).device

    @torch.no_grad()
    def segment(self, x: torch.Tensor, decoder: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """One segment of 44.1 kHz audio (L,) -> sources (V, L), f0 (V, T) Hz, voicing (T, V), timbre (T, V, D)."""
        x = x.to(self.device)
        o = self.transcriber(self.feat(x[None]), return_encoded=True)
        voicing = o["voicing_logits"].sigmoid()
        if (decoder or self.decoder) == "viterbi":                            # one smooth path per slot
            pl = o["pitch_logits"][0]                                         # (T, V, K+1)
            voiced = (voicing[0] > 0.5) & (pl.argmax(-1) != NUM_BINS)
            path = viterbi_bins(pl.transpose(0, 1), voiced.t(), NUM_BINS)     # (V, T)
            hz = torch.as_tensor(BIN_FREQS, dtype=torch.float32, device=pl.device)[path.clamp(max=NUM_BINS - 1)]
            f0 = torch.where(voiced.t(), hz, torch.zeros_like(hz))[None]      # (1, V, T)
        else:
            f0 = predicted_f0_hz(o["pitch_logits"].softmax(-1), voicing)        # per-frame argmax, as in the paper
        X = torch.stft(x, self.n_fft, self.hop, window=self.win, center=True, return_complex=True)
        T = min(o["encoded"].shape[1], X.shape[1], f0.shape[2])
        masks = self.head(o["encoded"][:, :T], harmonic_prior(f0[..., :T], self.freqs))
        src = apply_masks(X[..., :T][None], masks, self.n_fft, self.hop, self.win, x.shape[0])[0]
        return {"sources": src, "f0": f0[0, :, :T], "voicing": voicing[0, :T], "timbre": o["timbre_emb"][0, :T]}

    @torch.no_grad()
    def separate(self, audio: Union[np.ndarray, torch.Tensor], sr: int, segment_sec: float = 30.0,
                 min_active_frac: float = 0.02, decoder: Optional[str] = None) -> Dict[str, np.ndarray]:
        """Returns sources (V, L) at the input rate, f0 (V, T) Hz with 0 = silent, times (T,), and
        active (V,) — slots voiced for at least `min_active_frac` of the frames. Inactive slots are near-silent."""
        decoder = decoder or self.decoder
        if decoder not in ("viterbi", "argmax"):
            raise ValueError("decoder must be 'viterbi' or 'argmax'")
        x = torch.as_tensor(audio, dtype=torch.float32)
        if x.ndim == 2:                                          # (L, C) as returned by soundfile
            x = x.mean(1) if x.shape[1] < x.shape[0] else x.mean(0)
        L_in = x.shape[0]
        if sr != self.sr:
            x = AF.resample(x, sr, self.sr)
        span = max(1, round(segment_sec * self.sr / self.hop)) * self.hop
        outs: List[Dict[str, torch.Tensor]] = [self.segment(x[s: s + span], decoder) for s in range(0, max(1, x.shape[0]), span)]

        prev = None
        for i, o in enumerate(outs):                             # link slots across segments by timbre
            w = o["voicing"].clamp_min(1e-3)
            cur = torch.nn.functional.normalize((o["timbre"] * w[..., None]).sum(0) / w.sum(0)[:, None], dim=-1)
            if prev is not None:
                _, col = linear_sum_assignment(-(prev @ cur.T).cpu().numpy())
                p = torch.as_tensor(col, device=cur.device)
                o["sources"], o["f0"], o["voicing"] = o["sources"][p], o["f0"][p], o["voicing"][:, p]
                cur = cur[p]
            prev = cur if prev is None else torch.nn.functional.normalize(prev + cur, dim=-1)

        src = torch.cat([o["sources"] for o in outs], 1)
        f0 = torch.cat([o["f0"] for o in outs], 1)
        if sr != self.sr:
            src = AF.resample(src, self.sr, sr)
        src = src[:, :L_in]
        active = (f0 > 0).float().mean(1) >= min_active_frac
        return {"sources": src.cpu().numpy(), "f0": f0.cpu().numpy(), "active": active.cpu().numpy(),
                "times": np.arange(f0.shape[1]) * self.hop / self.sr}
