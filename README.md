<div align="center">

# 🎬 NemoScribe

### AI Subtitle Generator — Convert Video to SRT with NVIDIA NeMo Speech-to-Text

**Fast, local, GPU-accelerated automatic transcription with word-level timestamps.**<br>
**A free, offline alternative to cloud captioning services.**

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.2-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![NVIDIA NeMo](https://img.shields.io/badge/built%20on-NeMo%20Speech%203.1-76b900.svg)](https://github.com/NVIDIA-NeMo/Speech)
[![Model](https://img.shields.io/badge/model-Parakeet--TDT-orange.svg)](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
![Status](https://img.shields.io/badge/status-ON%20HOLD-red.svg)
[![GitHub stars](https://img.shields.io/github/stars/charles1018/NemoScribe?style=social)](https://github.com/charles1018/NemoScribe)

**English** | [繁體中文](README.zh-TW.md)

[Quick Start](#-quick-start) • [Installation](#-installation) • [Configuration](#-configuration-reference) • [Models](#-recommended-models) • [Tuning Guide](docs/TUNING_GUIDE.md)

</div>

---

> [!CAUTION]
> ### 🛑 **Project Status: Development Paused (ON HOLD — since 2026-12-09)**
>
> **Active development on NemoScribe is paused.**
>
> The current codebase and locked environment (`NeMo Speech 3.1` + `nvidia/parakeet-tdt-0.6b-v2`, maintenance-updated on 2026-12-19) remain working and verified. **Development will only resume if NVIDIA releases a newer, clearly stronger offline NeMo ASR model that fits consumer GPUs (~8 GB VRAM) and outperforms current open-weight alternatives.**
>
> *(As of December 2026, `parakeet-tdt-0.6b-v2` weights have not changed since April 2025; `nemotron-labs-unified-asr-0.6b` targets streaming/multilingual NeMo 3.1; and `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` is a 30B MoE SpeechLM outside the `.nemo` Parakeet-TDT pipeline and 8 GB VRAM class.)*

**NemoScribe** is a command-line **speech-to-text subtitle generator** that converts video files (MP4, MKV, AVI, MOV, WebM) into accurately timed **SRT subtitles** — entirely on your own machine. Built on the [NVIDIA NeMo Speech](https://github.com/NVIDIA-NeMo/Speech) ASR framework with [Parakeet-TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) as the default model, it delivers state-of-the-art English **automatic speech recognition (ASR)** with word-level timestamps, and handles long audio (up to 3 hours) through chunked inference.

```
video.mp4 ─► FFmpeg ─► VAD speech detection ─► NeMo ASR (Parakeet-TDT) ─► ITN / LLM correction ─► video.srt
```

## 💡 Why NemoScribe?

| | |
|---|---|
| 🏆 **State-of-the-art accuracy** | Parakeet-TDT-0.6B-v2 is a top-ranked English model on the [HuggingFace Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard), ahead of much larger models including Whisper-large-v3 |
| ⚡ **Blazing fast** | Up to ~240× realtime on a consumer GPU — transcribe a full TV episode in well under a minute |
| 🔒 **100% local & private** | Your audio never leaves your machine. No cloud upload, no subscription, no per-minute fees |
| 🎯 **Accurate timestamps** | Word-level and segment-level timestamps straight from the model — no forced alignment hacks |
| 🎭 **Tuned for real content** | VAD presets and punctuation-based segmentation optimized for movies, TV drama, and dialogue-dense audio |
| 🤖 **Optional AI cleanup** | LLM post-processing (OpenAI / Anthropic) fixes character names, proper nouns, and homophones |

**Use cases**: subtitling movies and TV shows, transcribing lectures and tutorials, captioning YouTube videos, interview and podcast transcription, accessibility captions (SDH/CC).

## 📑 Table of Contents

- [Features](#-features)
- [Requirements](#-requirements)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage Examples](#-usage-examples)
- [Configuration Reference](#-configuration-reference)
- [Recommended Models](#-recommended-models)
- [Long Audio Support](#-long-audio-support)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)
- [References](#-references)

## ✨ Features

- **Accurate Timestamps**: Word-level and segment-level timestamps from NeMo ASR models
- **Long Audio Support**: Process videos up to 3 hours with automatic chunking
- **Voice Activity Detection (VAD)**: Filter non-speech content to reduce hallucinations
- **Smart Segmentation**: Split audio at silence boundaries, not mid-speech
- **Inverse Text Normalization (ITN)**: Convert spoken forms to written forms ("twenty five" → "25")
- **LLM Post-processing**: Fix character names and transcription errors using AI (OpenAI/Anthropic)
- **GPU Accelerated**: about 160x realtime on an RTX 3070 Laptop GPU; NeMo's CUDA graph decoder is opt-in for stability
- **Batch Processing**: Process entire directories of videos

## 📋 Requirements

| Requirement | Details |
|-------------|---------|
| **OS** | Windows 10/11, Linux |
| **Python** | 3.12+ (3.12 is the project validation target) |
| **Package Manager** | [uv](https://docs.astral.sh/uv/) (recommended) |
| **CUDA Toolkit** | Default cu132 (13.2). PyTorch 2.15 also provides cu126/cu130 wheels. |
| **FFmpeg** | Required for audio extraction |
| **Hardware** | NVIDIA GPU with CUDA (recommended) |

### FFmpeg Installation

- **Windows**: Download from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/), extract, add `bin` folder to PATH
- **Linux (Debian / Ubuntu / Linux Mint)**: `sudo apt install ffmpeg`
- **Linux (Fedora)**: Enable [RPM Fusion](https://rpmfusion.org/Configuration) (`free`) for full codec support, then install `ffmpeg`:
  ```bash
  sudo dnf install ffmpeg
  # If Fedora's ffmpeg-free is already installed, replace it with:
  sudo dnf swap ffmpeg-free ffmpeg --allowerasing
  ```

## 📦 Installation

### 1. Install uv

```powershell
# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# Linux/macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone the Repository

```bash
git clone https://github.com/charles1018/NemoScribe.git
cd NemoScribe
```

### 3. Install Dependencies

```bash
uv sync --python 3.12
```

The lockfile resolves the stable `nemo-toolkit[asr]` 3.1 line (with Lightning 2.6.6, Hydra Core 1.3.8, and OmegaConf 2.3.0) alongside PyTorch 2.15 and CUDA 13.2 wheels. NeMo-sensitive dependencies are constrained to the validated Transformers 5.x, NumPy 2.x, and ONNX 1.23 lines.

### 4. Configure CUDA (Strongly Recommended)

**GPU acceleration is strongly recommended** for reasonable transcription speed. The project is pre-configured to install the CUDA 13.2 PyTorch wheel on supported Linux/Windows systems, so GPU users only need to run `uv sync --python 3.12`.

> **Note**: PyTorch 2.15 publishes CUDA 12.6, 13.0, and 13.2 wheels. CUDA 13.2 matches the current NeMo Speech 3.1 CUDA line. See [PyTorch Get Started](https://pytorch.org/get-started/locally/) for the current matrix.

If you need a different CUDA version, modify `pyproject.toml`:

**CUDA 13.2 (Default, Recommended):**
```toml
[[tool.uv.index]]
name = "pytorch"
url = "https://download.pytorch.org/whl/cu132"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch" }
torchvision = { index = "pytorch" }
torchaudio = { index = "pytorch" }
```

**CUDA 13.0:**
```toml
[[tool.uv.index]]
name = "pytorch"
url = "https://download.pytorch.org/whl/cu130"
explicit = true
```

**CUDA 12.6:**
```toml
[[tool.uv.index]]
name = "pytorch"
url = "https://download.pytorch.org/whl/cu126"
explicit = true
```

Then re-sync:
```bash
uv sync
```

### Fedora Notes

- **NVIDIA Driver & CUDA**: Install the proprietary NVIDIA driver and CUDA user-space libraries from RPM Fusion (`nonfree`), e.g. `akmod-nvidia` and `xorg-x11-drv-nvidia-cuda`, and confirm GPU detection with `nvidia-smi`. Because the PyTorch `cu132` wheels bundle the CUDA runtime libraries, a separate system CUDA Toolkit is not required for inference.
- **Python 3.12**: Newer Fedora releases ship a newer system Python (for example, Python 3.15 on Fedora 45). Running `uv sync --python 3.12` automatically downloads and uses a uv-managed Python 3.12 without affecting the system Python.
- **Verified Environment**: Verified on Fedora 45 (RTX 3070 Laptop GPU, NVIDIA driver `620.85.02`, RPM Fusion `ffmpeg 9.0.3`, `uv`, Python 3.12.16, PyTorch `2.15.0+cu132`, NeMo Speech `3.1.0`) across `check_cuda.py`, the 23-test suite, and multi-chunk GPU transcription (including `ab_test.vad=true` and `decoding.use_cuda_graph_decoder=true`).

### Optional: LLM Post-processing

To enable AI-powered subtitle correction (fixes character names, proper nouns):

```bash
uv sync --extra llm
```

Then create a `.env` file with your API key:
```bash
cp .env.example .env
# Edit .env: OPENAI_API_KEY=sk-... or ANTHROPIC_API_KEY=sk-ant-...
```

### 5. Verify Setup

```bash
uv run python scripts/check_cuda.py
# Expected output: CUDA available: True
```

## 🚀 Quick Start

```bash
# Basic usage
uv run nemoscribe video_path="video.mp4"

# With VAD (useful for noisy audio, but not always best)
uv run nemoscribe video_path="video.mp4" vad.enabled=true

# Generate both VAD and no-VAD candidates (recommended when unsure)
uv run nemoscribe video_path="video.mp4" ab_test.vad=true

# Batch processing
uv run nemoscribe video_dir=/path/to/videos/ output_dir=/path/to/subtitles/
```

> **📖 Advanced Tuning:** For optimal parameter configurations for different scenarios (drama, news, technical tutorials), see [TUNING_GUIDE.md](docs/TUNING_GUIDE.md).

## 🎯 Usage Examples

### Subtitle Formatting

```bash
uv run nemoscribe video_path=video.mp4 \
  subtitle.max_chars_per_line=32 \
  subtitle.max_segment_duration=3.0 \
  subtitle.word_gap_threshold=0.5

# Disable word gap splitting
uv run nemoscribe video_path=video.mp4 subtitle.word_gap_threshold=null
```

### Device and Precision

```bash
# Force CPU
uv run nemoscribe video_path=video.mp4 cuda=-1

# Specific GPU
uv run nemoscribe video_path=video.mp4 cuda=0

# Force float32 precision
uv run nemoscribe video_path=video.mp4 compute_dtype=float32
```

### VAD Configuration

```bash
# Enable VAD with smart segmentation
uv run nemoscribe video_path=video.mp4 \
  vad.enabled=true \
  audio.smart_segmentation=true

# Adjust VAD sensitivity (optimized for drama/movie)
uv run nemoscribe video_path=video.mp4 \
  compute_dtype=float32 \
  vad.enabled=true \
  vad.onset=0.2 \
  vad.offset=0.1 \
  vad.min_duration_off=0.05 \
  vad.pad_onset=0.1 \
  vad.pad_offset=0.1 \
  decoding.rnnt_fused_batch_size=0 \
  decoding.segment_gap_threshold=20
```

Chicago Fire S12E01 validation on 2026-05-05 with NeMo 2.7.3 showed that `compute_dtype=float32` and `decoding.rnnt_fused_batch_size=0` are still the stable CUDA settings on an RTX 3070 Laptop GPU. In that sample, no-VAD produced slightly more complete output than VAD, so use `ab_test.vad=true` when you want the safer choice without manually running two commands.

The 2026-08-12 NeMo Speech 3.0 upgrade revalidated both the default and the higher-risk `float32` + VAD + `rnnt_fused_batch_size=0` paths on the same GPU class. Both produced identical, monotonic subtitles for the smoke sample.

Full-episode revalidation on 2026-11-13 (Chicago Fire S12E01, 42 min; NeMo Speech 3.0, PyTorch 2.13/CUDA 13.2, RTX 3070 Laptop GPU): NeMo's CUDA graph decoder aborted the process with `CUDA error: an illegal memory access` in every run, including with `compute_dtype=float32` + `rnnt_fused_batch_size=0` — that option never controlled CUDA graphs. NemoScribe disables the CUDA graph decoder by default (`decoding.use_cuda_graph_decoder=false`); the default, VAD, and `ab_test.vad=true` runs then all completed at about 160x realtime, and the output is identical to the CUDA graph decoder on a short sample. `rnnt_fused_batch_size=0` in the commands here is harmless but no longer needed.

The 2026-12-19 NeMo Speech 3.1.0 upgrade pulls in upstream PR `#16330`, which fixes the `torch.cuda.empty_cache()` root cause behind that CUDA graph decoder crash. On an RTX 3070 Laptop GPU with PyTorch 2.15/CUDA 13.2, multi-chunk runs (927s audio across 4 and 10 chunks, both `bfloat16` and `float32` + VAD) completed cleanly with `decoding.use_cuda_graph_decoder=true` at ~150–179x realtime (~2x faster than the PyTorch decoder) and byte-identical SRT output. `decoding.use_cuda_graph_decoder` remains `false` by default as a conservative safeguard; opt in with `decoding.use_cuda_graph_decoder=true` for faster decoding.

### VAD A/B Test

```bash
uv run nemoscribe video_path=video.mp4 \
  output_path=tmp_outputs/video.srt \
  compute_dtype=float32 \
  decoding.rnnt_fused_batch_size=0 \
  ab_test.vad=true
```

This writes both `video.vad.srt` and `video.no_vad.srt` using the same ASR settings. Use this when you want two candidate subtitles without manually running the command twice. VAD can reduce hallucinations on noisy audio, while no-VAD may preserve more dialogue on clean drama/movie audio.

### ITN (Inverse Text Normalization)

```bash
# Enable ITN (requires nemo_text_processing)
uv run nemoscribe video_path=video.mp4 postprocessing.enable_itn=true

# For models with auto-capitalization
uv run nemoscribe video_path=video.mp4 \
  postprocessing.enable_itn=true \
  postprocessing.itn_input_case=cased

# Install ITN dependency
uv sync --extra itn
```

**ITN Examples:**
- `"twenty five dollars"` → `"$25"`
- `"january first twenty twenty five"` → `"January 1, 2025"`
- `"three point one four"` → `"3.14"`
- `"the meeting is at ten thirty am"` → `"the meeting is at 10:30 a.m."`

### LLM Post-processing

Fix transcription errors (character names, proper nouns) using an LLM:

```bash
# Using OpenAI GPT-5.4 mini (the default provider and model; cost-efficient)
uv run nemoscribe video_path=video.mp4 \
  vad.enabled=true \
  llm_postprocess.enabled=true

# Using Anthropic Claude Sonnet 5 (set both provider and model)
uv run nemoscribe video_path=video.mp4 \
  vad.enabled=true \
  llm_postprocess.enabled=true \
  llm_postprocess.provider=anthropic \
  llm_postprocess.model=claude-sonnet-5
```

Provider pricing changes over time and actual cost depends on subtitle count. Check the official provider pricing pages before running large batches.

**What it fixes:**
- Character names: `"Alias of us"` → `"Kylie Estevez"`, `"Herman"` → `"Herrmann"`
- Proper nouns and technical terms
- Homophones: `their/there`, `to/too`

**Known limitations:**
- May over-correct ~10% of segments (mostly minor changes)
- Semantic errors remain challenging
- Requires API key and internet connection

### Performance Measurement

```bash
uv run nemoscribe video_path=video.mp4 performance.calculate_rtfx=true
# Example output: RTFx=15.2x realtime (transcribed 600s in 39.5s)
```

## 🔧 Configuration Reference

### Main Options

| Option | Default | Description |
|--------|---------|-------------|
| `video_path` | - | Path to input video file |
| `video_dir` | - | Path to directory containing videos |
| `output_path` | auto | Output SRT file path |
| `output_dir` | auto | Output directory for batch processing |
| `pretrained_name` | `nvidia/parakeet-tdt-0.6b-v2` | Pretrained ASR model |
| `model_path` | - | Path to local .nemo checkpoint |
| `cuda` | auto | CUDA device ID (None=auto, negative=CPU) |
| `compute_dtype` | auto | `float32`, `bfloat16`, or `float16` |
| `overwrite` | true | Overwrite existing SRT files |

### Subtitle Formatting (`subtitle.*`)

| Option | Default | Description |
|--------|---------|-------------|
| `max_chars_per_line` | 42 | Maximum characters per subtitle line |
| `max_segment_duration` | 5.0 | Maximum seconds per subtitle segment |
| `word_gap_threshold` | 0.8 | New segment if word gap >= this (seconds) |

### Audio Processing (`audio.*`)

| Option | Default | Description |
|--------|---------|-------------|
| `sample_rate` | 16000 | Audio sample rate for ASR |
| `max_chunk_duration` | 300.0 | Max chunk size (5 min, safe for 8GB GPU) |
| `chunk_overlap` | 2.0 | Overlap between chunks (seconds) |
| `smart_segmentation` | true | Use VAD-based optimal split points |
| `min_silence_for_split` | 0.3 | Minimum silence duration for split point |
| `prefer_longer_silence` | true | Prefer splitting at longer silences |

### VAD Configuration (`vad.*`)

| Option | Default | Description |
|--------|---------|-------------|
| `enabled` | false | Enable Voice Activity Detection |
| `model` | `vad_multilingual_frame_marblenet` | NeMo registry model name or trusted local `.nemo` path (`.ckpt` is rejected) |
| `onset` | 0.3 | Speech detection onset threshold (0-1) |
| `offset` | 0.3 | Speech detection offset threshold (0-1) |
| `pad_onset` | 0.2 | Padding before speech segments (seconds) |
| `pad_offset` | 0.2 | Padding after speech segments (seconds) |
| `min_duration_on` | 0.2 | Minimum speech segment duration |
| `min_duration_off` | 0.2 | Minimum non-speech gap to merge |

### Decoding Optimization (`decoding.*`)

| Option | Default | Description |
|--------|---------|-------------|
| `rnnt_fused_batch_size` | -1 | Joint fused batch size (<=0 disables the fused step). Does not control CUDA graphs |
| `use_cuda_graph_decoder` | false | NeMo CUDA graph greedy decoder. Off by default as a conservative safeguard (NeMo 3.1.0 fixed the `empty_cache()` crash; opt in with `true` for ~2x faster decoding with identical output) |
| `rnnt_timestamp_type` | "all" | Timestamp type: "char", "word", "segment", "all" |
| `ctc_timestamp_type` | "all" | CTC timestamp type |
| `segment_separators` | `[".", "?", "!"]` | Split segments at punctuation marks |
| `segment_gap_threshold` | None | Positive integer in frames; splits on large inter-word gaps and remains compatible with `segment_separators` |

Internally, NemoScribe maps `segment_separators` to whichever NeMo decoding config field is available (`segment_separators` or the historical `segment_seperators` spelling).

### Post-processing (`postprocessing.*`)

| Option | Default | Description |
|--------|---------|-------------|
| `enable_itn` | false | Enable Inverse Text Normalization |
| `itn_lang` | "en" | Language for ITN |
| `itn_input_case` | "lower_cased" | Input case: "lower_cased" or "cased" |

### A/B Test (`ab_test.*`)

| Option | Default | Description |
|--------|---------|-------------|
| `vad` | false | Generate both `.vad.srt` and `.no_vad.srt` candidates |

### LLM Post-processing (`llm_postprocess.*`)

| Option | Default | Description |
|--------|---------|-------------|
| `enabled` | false | Enable LLM-based subtitle correction |
| `provider` | "openai" | LLM provider: "openai" or "anthropic" |
| `model` | "gpt-5.4-mini" | Model name (provider-specific; set it whenever you change `provider`) |
| `api_key` | None | API key (None = read from environment) |
| `batch_size` | 20 | Segments per LLM request |
| `max_retries` | 3 | Max validation/retry attempts per batch |
| `timeout` | 30 | API request timeout (seconds) |

### Performance (`performance.*`)

| Option | Default | Description |
|--------|---------|-------------|
| `calculate_rtfx` | false | Calculate Real-Time Factor (RTFx) |
| `warmup_steps` | 1 | Warmup iterations before timing |

### Logging (`logging.*`)

| Option | Default | Description |
|--------|---------|-------------|
| `verbose` | false | Show all NeMo internal logs (useful for debugging) |
| `suppress_repetitive_logs` | true | Suppress repetitive NeMo logs during chunk processing |

## 🤖 Recommended Models

| Model | Speed | Accuracy | Features |
|-------|-------|----------|----------|
| `nvidia/parakeet-tdt-0.6b-v2` | Fast | **Best (EN)** | **Default**. 1.69% WER, auto-punctuation |
| `nvidia/parakeet-tdt-0.6b-v3` | Fast | Excellent | Multilingual (25 languages), auto language detection |
| `nvidia/parakeet-tdt-1.1b` | Medium | Best | Highest accuracy, no auto-punctuation |
| `nvidia/parakeet-ctc-1.1b` | Fastest | Good | Fastest inference |
| `nvidia/canary-1b-v2` | Medium | Good | Multilingual, supports translation |

### Model Selection Guide

- **English subtitles**: `parakeet-tdt-0.6b-v2` (default, best out-of-box experience)
- **Multilingual**: `parakeet-tdt-0.6b-v3` (25 languages, auto-detection)
- **Highest accuracy**: `parakeet-tdt-1.1b` (lowest WER, but no punctuation)
- **Fastest speed**: `parakeet-ctc-1.1b`
- **Translation**: `canary-1b-v2` (25 languages, transcription + translation)

> **Note**: `parakeet-tdt-1.1b` produces lowercase output without punctuation. The script automatically uses word-level timestamps to generate fine-grained subtitles.

> **Known model limitation**: `parakeet-tdt-0.6b-v2` may drop repeated words and false starts (disfluencies) — a known regression vs the 1.1b model ([discussion #8](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/discussions/8)). If verbatim disfluencies matter (e.g. stuttered or repeated lines), consider `parakeet-tdt-1.1b`.

> **Tip**: You can try the default model without a GPU via the free hosted API on [build.nvidia.com](https://build.nvidia.com/nvidia/parakeet-tdt-0_6b-v2).

## 🎵 Long Audio Support

The script uses **audio chunking** to handle videos of any length:

- Automatically splits long audio into smaller chunks (default: 5 minutes)
- Chunks overlap (default: 2 seconds) to ensure accurate boundaries
- Merges subtitles from all chunks, handling duplicates automatically
- Long-audio attention tweaks are gated by `audio.long_audio_threshold` (default disables; lower to enable)

**GPU Memory Recommendations:**

| GPU VRAM | `max_chunk_duration` |
|----------|---------------------|
| 8GB | 120–300 (default 300) |
| 16GB | 600 |
| 24GB+ | 0 (no chunking) |

> **Note**: On 8GB GPUs with `compute_dtype=float32`, dialogue-dense content can OOM at the default 300s because smart segmentation may produce longer continuous-speech chunks (verified on Yellowstone S03E01 with an RTX 3070 8GB). If you hit `CUDA out of memory`, set `audio.max_chunk_duration=120`.

## 🕐 Timestamp Priority

The script obtains timestamps in this priority order:

1. **Segment-level**: Direct segment timestamps from model (most accurate)
2. **Word-level**: Word timestamps grouped by line length/duration/gaps
3. **Fallback**: Estimated by speech rate (~150 words/min) when no timestamps available

> **Auto Fallback**: If average segment length exceeds `max_segment_duration * 2` (e.g., models without punctuation), the script automatically switches to word-level timestamps.

## 📁 Project Structure

```
nemoscribe/
├── __init__.py        # Package entry, version info
├── __main__.py        # python -m nemoscribe support
├── cli.py             # CLI parsing and entry point
├── config.py          # All dataclass configurations
├── audio.py           # Audio processing with ffmpeg
├── vad.py             # Voice Activity Detection
├── transcriber.py     # ASR model and transcription
├── srt.py             # SRT formatting and output
├── postprocess.py     # ITN, segment merging
├── llm_postprocess.py # LLM-based subtitle correction
└── log_utils.py       # Log filtering
```

## 📹 Supported Video Formats

`.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.m4v`

## 📝 Example Output

```srt
1
00:00:00,120 --> 00:00:03,450
Welcome to our show today.

2
00:00:03,680 --> 00:00:07,200
We have an exciting episode planned for you.

3
00:00:07,450 --> 00:00:11,800
Let's get started with our first topic.
```

## 🧪 Testing

```bash
# Run all tests
uv run python tests/test_improvements.py

# Run specific test
uv run python tests/test_improvements.py --test vad
uv run python tests/test_improvements.py --test itn
uv run python tests/test_improvements.py --test segmentation
uv run python tests/test_improvements.py --test metrics

# Available tests: baseline, vad, itn, decoding, nemo_api, segmentation, merging, performance, ab_test, metrics, srt, srt_edge, path, cli, cli_list, llm, llm_cli, llm_validation, llm_parsing, llm_fallback, llm_validation_fallback, llm_response, full
```

### Test Coverage

- **baseline_config**: Default configuration backward compatibility
- **vad_config**: VAD configuration correctness
- **itn_functions**: ITN normalization functionality
- **decoding_config**: Decoding configuration (CUDA graph decoder toggle, segment splitting)
- **nemo_api_compatibility**: NeMo decoding config alias compatibility
- **smart_segmentation**: Smart segmentation logic
- **segment_merging**: Overlapping segment merging and chunk-boundary merging (only duplicates straddling a chunk boundary are merged)
- **performance_config**: Performance configuration
- **ab_test_config**: VAD A/B test configuration and output path helpers
- **quality_metrics**: WER/CER calculation
- **srt_formatting**: SRT formatting
- **srt_edge_cases**: SRT edge case handling (empty segments, special characters)
- **path_validation**: Path validation and security checks
- **cli_config_override**: CLI configuration override functionality
- **llm_config**: LLM post-processing configuration defaults
- **llm_cli_override**: LLM CLI parameter overrides
- **llm_validation**: Batch result similarity validation
- **llm_parsing**: JSON response parsing and prompt building
- **llm_fallback**: Graceful fallback when disabled or no API key
- **llm_validation_fallback**: Invalid LLM corrections fall back to the original batch
- **llm_response_handling**: Provider response parsing (thinking blocks, empty replies) and request parameters
- **full_config**: Complete configuration combination

## 📊 Quality Metrics

Calculate transcription quality using NeMo's official tools:

```python
from tests.test_improvements import calculate_transcription_quality

result = calculate_transcription_quality(
    hypothesis="transcribed text",
    reference="ground truth text"
)
print(f"WER: {result['wer']:.2%}")
print(f"CER: {result['cer']:.2%}")
```

Output includes: `wer`, `cer`, `insertion_rate`, `deletion_rate`, `substitution_rate`

## 🆘 Troubleshooting

### CUDA Out of Memory

Reduce chunk size:
```bash
uv run nemoscribe video_path=video.mp4 audio.max_chunk_duration=180.0
```

### Timestamps Not Accurate

Use a model with timestamp support (`parakeet-tdt-*` recommended) and adjust segmentation parameters:
```bash
uv run nemoscribe video_path=video.mp4 \
  subtitle.max_segment_duration=3.0 \
  subtitle.word_gap_threshold=0.5
```

### Model Download Slow

Models are automatically downloaded from HuggingFace/NGC on first use. For slow connections:
```bash
# Use HuggingFace mirror (China mainland)
export HF_ENDPOINT=https://hf-mirror.com
```

## ❓ FAQ

**How is NemoScribe different from OpenAI Whisper?**
NemoScribe uses NVIDIA NeMo's Parakeet-TDT models, which rank above Whisper-large-v3 in English word error rate on the HuggingFace Open ASR Leaderboard while being far smaller and faster (up to ~240× realtime on GPU). Whisper supports more languages out of the box; for English video subtitling, Parakeet-TDT typically gives better accuracy per second of compute, plus native word-level timestamps.

**Does it work offline?**
Yes. After the first model download, transcription runs fully offline on your machine. Only the optional LLM post-processing step requires an internet connection.

**Can it generate subtitles for languages other than English?**
Yes — switch to `nvidia/parakeet-tdt-0.6b-v3` (25 languages with auto-detection) or `nvidia/canary-1b-v2` (transcription + translation) via `pretrained_name=...`.

**Do I need a GPU?**
A CUDA-capable NVIDIA GPU is strongly recommended (8GB VRAM is enough). CPU mode works (`cuda=-1`) but is much slower.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository at [github.com/charles1018/NemoScribe](https://github.com/charles1018/NemoScribe)
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

For bug reports and feature requests, please [open an issue](https://github.com/charles1018/NemoScribe/issues).

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

NemoScribe is built upon the following open-source projects:

- **[NVIDIA NeMo Speech](https://github.com/NVIDIA-NeMo/Speech)** - Speech AI toolkit for ASR, TTS, and audio processing (Apache 2.0 License)
- **[Parakeet-TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)** - NVIDIA's state-of-the-art ASR model (CC-BY-4.0 License)

We thank NVIDIA for making these excellent tools and models available to the community.

## 📚 References

### Model Resources

| Resource | Description |
|----------|-------------|
| [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | Default model, architecture and best practices |
| [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | Multilingual version, 25 languages |
| [nvidia/canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2) | Multilingual with translation support |
| [HuggingFace Space Demo](https://huggingface.co/spaces/nvidia/parakeet-tdt-0.6b-v2) | Official demo with long audio handling |

### NeMo Framework References

| File Path | Description |
|-----------|-------------|
| `examples/asr/transcribe_speech.py` | Main architecture reference |
| `nemo/collections/asr/parts/utils/transcribe_utils.py` | Core utilities: `get_inference_device()`, `get_inference_dtype()` |
| `nemo/collections/asr/parts/utils/rnnt_utils.py` | `Hypothesis` class, timestamp data structure |

### Key Implementation Details

**Long Audio Optimization** (from HuggingFace Space):
```python
# Switch to local attention for memory efficiency on audio >8 minutes
model.change_attention_model("rel_pos_local_attn", [256, 256])
model.change_subsampling_conv_chunking_factor(1)  # 1 = auto select
```

**Timestamp Data Structure** (from `Hypothesis`):
```python
{
    'segment': [{'start': float, 'end': float, 'segment': str}, ...],
    'word': [{'start': float, 'end': float, 'word': str}, ...],
    'char': [...]  # character-level timestamps
}
```

### Documentation

- [NeMo Speech Documentation](https://docs.nvidia.com/nemo/speech/latest/)
- [NeMo Speech GitHub Repository](https://github.com/NVIDIA-NeMo/Speech)
- [Parakeet Model Card](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/parakeet-tdt-0.6b-v2)

---

<div align="center">

**If NemoScribe saves you time, consider giving it a ⭐ — it helps others find the project!**

*NemoScribe — automatic subtitle generation, video transcription, and speech-to-text for everyone.*

</div>
