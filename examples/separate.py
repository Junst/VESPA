"""Separate an a cappella recording into one file per singer.

    python examples/separate.py ensemble.wav --out ensemble_voices/
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from vespa import VESPA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--out", default=None, help="output folder (default: <audio stem>_voices)")
    ap.add_argument("--all-slots", action="store_true", help="also write slots that stay silent")
    args = ap.parse_args()

    audio, sr = sf.read(args.audio, dtype="float32")
    model = VESPA.from_pretrained()
    out = model.separate(audio, sr)
    d = Path(args.out or Path(args.audio).with_suffix("").name + "_voices"); d.mkdir(parents=True, exist_ok=True)
    order = np.argsort([-np.median(f[f > 0]) if (f > 0).any() else 0 for f in out["f0"]])   # high to low voice
    n = 0
    for k in order:
        if not (out["active"][k] or args.all_slots):
            continue
        n += 1
        sf.write(d / f"voice{n}.wav", out["sources"][k], sr)
    print(f"wrote {n} voices to {d}/ (highest voice first)")


if __name__ == "__main__":
    main()
