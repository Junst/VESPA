# VESPA: Voice-flexible Ensemble Separation via Pitch-informed Analysis

**[Paper (arXiv)](https://arxiv.org/abs/2612.13907)** · **[Project page](https://junst.github.io/VESPA/)** · **[🤗 Hugging Face](https://huggingface.co/solbon1212/vespa)** · AAAI 2027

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
@inproceedings{koh2027vespa,
  title     = {{VESPA}: Voice-flexible Ensemble Separation via Pitch-informed Analysis},
  author    = {Koh, Junyoung and Kim, Jungwoo and Sesmat, Thomas and Tok, Zeynel and Kim, Carl S.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
