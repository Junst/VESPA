# VESPA: Voice-flexible Ensemble Separation via Pitch-informed Analysis

[![arXiv](https://img.shields.io/badge/arXiv-2612.13907-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.13907) ![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f4e9c) [![Project page](https://img.shields.io/badge/Project-Page-2ea44f?logo=googlechrome&logoColor=white)](https://junst.github.io/VESPA/) [![GitHub](https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white)](https://github.com/Junst/VESPA) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffcc4d)](https://huggingface.co/solbon1212/vespa)

VESPA separates an a cappella ensemble recording into one waveform per singer. A frozen
voice-flexible multi-pitch estimator ([M0TET](https://github.com/Junst/M0TET)) predicts an F0 trajectory,
voicing and a timbre embedding for each of 5 slots. Each trajectory becomes a harmonic-comb prior
that biases a lightweight mask head (3.6M parameters) on the mixture STFT. The number of singers
does not need to be given: slots that the transcriber leaves silent produce no output.

## Install

```bash
git clone https://github.com/Junst/VESPA.git && cd VESPA
pip install -e .
```

## Usage

```bash
python examples/separate.py ensemble.wav --out ensemble_voices/
```

```python
import soundfile as sf
from vespa import VESPA

model = VESPA.from_pretrained()          # weights from the Hugging Face Hub
audio, sr = sf.read("ensemble.wav")
out = model.separate(audio, sr)
out["sources"]   # (5, L) one waveform per slot, at the input sample rate
out["active"]    # (5,) True for slots that carry a singer
out["f0"]        # (5, T) Hz per slot, 0 where silent; out["times"] gives the frame times
```

The separation head is downloaded from `solbon1212/vespa` and the frozen transcriber from the default
checkpoint of [`solbon1212/m0tet`](https://huggingface.co/solbon1212/m0tet); the `m0tet` package is installed as a dependency.

The F0 that builds each slot's harmonic prior is decoded with M0TET's Viterbi decoder by default
(`separate(..., decoder="viterbi")`), so a slot does not jump for a few frames onto another singer's pitch.
`decoder="argmax"` decodes each frame on its own, as in the paper; on the jaCappella test mixtures the two give the
same SI-SDR (7.09 vs 7.08 dB per voice).

Input is mixed to mono and resampled to 44.1 kHz internally. Long recordings are processed in
30 s segments, and slots are linked across segments by their timbre embeddings.

## Results

SI-SDR (dB) on the jaCappella test songs (melodic parts, 2–5 voices), by number of voices:

| voices | 2 | 3 | 4 | 5 | all |
|---|---|---|---|---|---|
| VESPA | 12.3 | 7.5 | 4.5 | 1.8 | 8.6 |

## License

The code is released under the [MIT License](LICENSE). The model weights on the Hugging Face Hub
([`solbon1212/vespa`](https://huggingface.co/solbon1212/vespa)) are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(non-commercial use only), as the training data include corpora restricted to non-commercial use (e.g., jaCappella).

## Citation

```bibtex
@misc{koh2026vespavoiceflexibleensembleseparation,
      title={VESPA: Voice-flexible Ensemble Separation via Pitch-informed Analysis}, 
      author={Junyoung Koh and Jungwoo Kim and Thomas Sesmat and Zeynel Tok and Carl S. Kim},
      year={2026},
      eprint={2612.13907},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2612.13907}, 
}

@misc{koh2026m0tetroleagnosticmultipitchestimation,
      title={M0TET: Role-agnostic Multi-pitch Estimation for Vocal Ensembles}, 
      author={Junyoung Koh and Hao-Wen Dong},
      year={2026},
      eprint={2612.08680},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2612.08680}, 
}

@misc{koh2026revisitinginputtimefrequencyrepresentations,
      title={Revisiting Input Time-frequency Representations in Multi-pitch Estimation for Vocal Ensembles}, 
      author={Junyoung Koh and Hao-Wen Dong},
      year={2026},
      eprint={2610.03656},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2610.03656}, 
}
```
