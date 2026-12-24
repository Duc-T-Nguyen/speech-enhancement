# Third-Party Licenses & Model Attributions

This project's original source code is licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).
Because this tool downloads and orchestrates third-party libraries and pretrained neural model weights at runtime, users and downstream distributors must also respect the licenses of each component listed below.

---

## 1. Pretrained Models & Weights

| Model / Checkpoint | Upstream Project | Code License | Weights License | Attribution / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **DeepFilterNet3** | [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | MIT or Apache-2.0 | MIT or Apache-2.0 | Dual-licensed; permissive for commercial & non-commercial use. |
| **MossFormer2_SE_48K** | [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) | Apache-2.0 | Apache-2.0 | Alibaba Speech Lab; retain Apache-2.0 notice. |
| **MossFormerGAN_SE_16K** | [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) | Apache-2.0 | Apache-2.0 | Alibaba Speech Lab; retain Apache-2.0 notice. |
| **MossFormer2_SR_48K** | [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) | Apache-2.0 | Apache-2.0 | Alibaba Speech Lab; retain Apache-2.0 notice. |
| **MossFormer2_SS_16K** | [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) | Apache-2.0 | Apache-2.0 | Alibaba Speech Lab; retain Apache-2.0 notice. |
| **FRCRN_SE_16K** | [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) | Apache-2.0 | Apache-2.0 | Alibaba Speech Lab; retain Apache-2.0 notice. |
| **MetricGAN+ (`metricgan-plus-voicebank`)** | [SpeechBrain](https://huggingface.co/speechbrain/metricgan-plus-voicebank) | Apache-2.0 | Apache-2.0 | SpeechBrain contributors; retain Apache-2.0 notice. |
| **VoiceFixer (`vf.ckpt`, `model.ckpt-1490000_trimed.pt`)** | [haoheliu/voicefixer](https://github.com/haoheliu/voicefixer) | MIT | **CC BY 4.0** | Must attribute Haohe Liu et al. and link to [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| **Demucs v4 (`htdemucs`, optional)** | [facebookresearch/demucs](https://github.com/facebookresearch/demucs) | MIT | MIT | Optional dependency (`pip install demucs`). |

---

## 2. Core Python Runtime Dependencies

| Package | License | Usage in Project |
| :--- | :--- | :--- |
| `fastapi` | MIT | HTTP API server (`api/main.py`) |
| `starlette` | BSD-3-Clause | Background cleanup tasks & worker threadpool (`api/main.py`) |
| `uvicorn` | BSD-3-Clause | ASGI server |
| `python-multipart` | Apache-2.0 | Audio file upload parsing |
| `huggingface_hub` | Apache-2.0 | Model checkpoint downloads (`clearvoice`, `voicefixer` CDN fallback) |
| `numpy` | BSD-3-Clause | Signal arrays & math |
| `scipy` | BSD-3-Clause | STFT/ISTFT, MMSE-LSA `exp1`, frequency filters, cubic declipping |
| `librosa` | ISC | Audio loading & resampling |
| `soundfile` | BSD-3-Clause | WAV/FLAC/OGG/MP3 reading & WAV writing |
| `torch` / `torchaudio` | BSD-3-Clause | Neural inference across CUDA / XPU / MPS / CPU |
| `speechbrain` | Apache-2.0 | MetricGAN+ inference |
| `deepfilternet` / `deepfilterlib` | MIT / Apache-2.0 | DeepFilterNet3 enhancement |
| `clearvoice` | Apache-2.0 | MossFormer2 / FRCRN enhancement, SR, and separation |
| `voicefixer` | MIT (code) | Generative formant restoration wrapper |
| `torchlibrosa` | MIT | VoiceFixer mel-spectrogram helper |
| `progressbar` | LGPL-2.1-or-later OR BSD-3-Clause | VoiceFixer dependency (elect BSD-3-Clause where applicable) |
| `GitPython` | BSD-3-Clause | VoiceFixer dependency |

---

## 3. Evaluation & Testing Dependencies (Important Commercial-Use Restriction)

| Package | License | Commercial-Use Note |
| :--- | :--- | :--- |
| `pystoi` | MIT | Used in `evaluate.py` and `test.py` for STOI/ESTOI metrics. Permissive. |
| **`pesq`** (`ludlows/PESQ`) | MIT wrapper + **ITU-T P.862 reference code** | **RESTRICTED FOR COMMERCIAL USE.** While the Python wrapper is MIT, the embedded ITU-T P.862 C reference source code restricts use outside academic/conformance research without a commercial PESQ license from OPTICOM GmbH or Psytechnics Ltd. `pesq` is **only** used in `evaluate.py` and `test.py` and is never required by the runtime API or enhancement pipeline. Do not ship `pesq` in commercial deployments without a commercial license. |
| `httpx` | BSD-3-Clause | Used in `test.py` for ASGI API tests. |

---

## 4. Sample Audio & Datasets

* **VoiceBank-DEMAND** (University of Edinburgh DataShare, Cassia Valentini-Botinhao et al., 2016, <https://datashare.ed.ac.uk/handle/10283/2791>): Licensed under **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**. Referenced in `README.md` for benchmarking and used for example sample audio in `data/` (`clean_sample.wav`, `noisy_sample.wav`, and derived `enhanced_audio.wav`).
