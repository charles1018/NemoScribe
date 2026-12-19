<div align="center">

# 🎬 NemoScribe

### AI 字幕產生器 — 使用 NVIDIA NeMo 語音辨識將影片轉換為 SRT 字幕

**快速、本機執行、GPU 加速的自動語音轉文字，支援字詞級時間戳記。**<br>
**免費、離線，無需仰賴雲端字幕服務。**

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-13.2-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![NVIDIA NeMo](https://img.shields.io/badge/built%20on-NeMo%20Speech%203.1-76b900.svg)](https://github.com/NVIDIA-NeMo/Speech)
[![Model](https://img.shields.io/badge/model-Parakeet--TDT-orange.svg)](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
![Status](https://img.shields.io/badge/status-ON%20HOLD-red.svg)
[![GitHub stars](https://img.shields.io/github/stars/charles1018/NemoScribe?style=social)](https://github.com/charles1018/NemoScribe)

[English](README.md) | **繁體中文**

[快速開始](#-快速開始) • [安裝步驟](#-安裝步驟) • [設定參考](#-設定參考) • [建議模型](#-建議模型) • [調校指南](docs/TUNING_GUIDE.zh-TW.md)

</div>

---

> [!CAUTION]
> ### 🛑 **專案狀態：已暫停主動開發（ON HOLD — 2026-12-09 起）**
>
> **NemoScribe 目前已暫停主動開發。**
>
> 現有程式碼與鎖定環境（`NeMo Speech 3.1` + `nvidia/parakeet-tdt-0.6b-v2`，於 2026-12-19 完成維護升級）仍維持可正常運作。**僅在 NVIDIA 上游發布適合消費級 GPU（約 8 GB VRAM）、且實測明顯超越現行開源替代方案的新一代離線 NeMo ASR 模型時，才會恢復開發。**
>
> *（截至 2026-12，`parakeet-tdt-0.6b-v2` 權重自 2025-04 起未更新；`nemotron-labs-unified-asr-0.6b` 屬串流／多語 NeMo 3.1 路線；`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` 則為 30B MoE 語音大模型，不屬 `.nemo` Parakeet-TDT 管線且超出 8 GB VRAM。）*

**NemoScribe** 是一個命令列**語音轉文字字幕產生器**，能將影片檔案（MP4、MKV、AVI、MOV、WebM）轉換為時間精確的 **SRT 字幕**——完全在你自己的機器上執行。基於 [NVIDIA NeMo Speech](https://github.com/NVIDIA-NeMo/Speech) ASR 框架建構，預設使用 [Parakeet-TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) 模型，提供最先進的英文**自動語音辨識（ASR）**與字詞級時間戳記，並透過分段推論支援長達 3 小時的音訊。

```
video.mp4 ─► FFmpeg ─► VAD 語音偵測 ─► NeMo ASR (Parakeet-TDT) ─► ITN / LLM 修正 ─► video.srt
```

## 💡 為什麼選擇 NemoScribe？

| | |
|---|---|
| 🏆 **頂尖準確度** | Parakeet-TDT-0.6B-v2 在 [HuggingFace Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) 上是排名領先的英文模型，超越包括 Whisper-large-v3 在內的更大型模型 |
| ⚡ **極速轉錄** | 消費級 GPU 上可達約 240 倍即時速度——一整集影集不到一分鐘即可完成轉錄 |
| 🔒 **100% 本機且隱私** | 音訊永遠不會離開你的機器。無雲端上傳、無訂閱費、無按分鐘計費 |
| 🎯 **精確時間戳記** | 直接從模型取得字詞級與片段級時間戳記——不需強制對齊（forced alignment）等額外手段 |
| 🎭 **針對實際內容調校** | VAD 預設值與標點分段針對電影、影集與對話密集的音訊最佳化 |
| 🤖 **選用 AI 修正** | LLM 後處理（OpenAI / Anthropic）修正人名、專有名詞與同音異字 |

**適用情境**：電影與影集字幕、課程與教學影片逐字稿、YouTube 影片字幕、訪談與 Podcast 轉錄、無障礙字幕（SDH/CC）。

## 📑 目錄

- [功能特色](#-功能特色)
- [系統需求](#-系統需求)
- [安裝步驟](#-安裝步驟)
- [快速開始](#-快速開始)
- [使用範例](#-使用範例)
- [設定參考](#-設定參考)
- [建議模型](#-建議模型)
- [長音訊支援](#-長音訊支援)
- [疑難排解](#-疑難排解)
- [貢獻指南](#-貢獻指南)
- [授權條款](#-授權條款)
- [致謝](#-致謝)
- [參考資源](#-參考資源)

## ✨ 功能特色

- **精確時間戳記**：從 NeMo ASR 模型取得字詞級與片段級時間戳記
- **長音訊支援**：透過自動分段處理長達 3 小時的影片
- **語音活動偵測 (VAD)**：過濾非語音內容以減少幻覺
- **智慧分段**：在靜音處分割音訊，而非語音中間
- **逆文字正規化 (ITN)**：將口語形式轉換為書寫形式（「twenty five」→「25」）
- **LLM 後處理**：使用 AI（OpenAI/Anthropic）修正人名與轉錄錯誤
- **GPU 加速**：在 RTX 3070 Laptop GPU 上約 160x realtime；為了穩定性，NeMo 的 CUDA graph 解碼器改為選用
- **批次處理**：處理整個目錄的影片檔案

## 📋 系統需求

| 需求 | 說明 |
|------|------|
| **作業系統** | Windows 10/11、Linux |
| **Python** | 3.12+（本專案以 3.12 為驗證版本）|
| **套件管理器** | [uv](https://docs.astral.sh/uv/)（建議）|
| **CUDA Toolkit** | 預設 cu132（13.2）。PyTorch 2.15 亦提供 cu126/cu130 wheels。|
| **FFmpeg** | 音訊擷取必備 |
| **硬體** | NVIDIA GPU 搭配 CUDA（建議）|

### FFmpeg 安裝

- **Windows**：從 [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) 下載，解壓縮後將 `bin` 資料夾加入 PATH
- **Linux（Debian / Ubuntu / Linux Mint）**：`sudo apt install ffmpeg`
- **Linux（Fedora）**：先啟用 [RPM Fusion](https://rpmfusion.org/Configuration)（`free` 軟體庫）以取得完整編解碼器支援，再安裝 `ffmpeg`：
  ```bash
  sudo dnf install ffmpeg
  # 若系統已安裝 Fedora 預設的 ffmpeg-free，改用下列指令替換：
  sudo dnf swap ffmpeg-free ffmpeg --allowerasing
  ```

## 📦 安裝步驟

### 1. 安裝 uv

```powershell
# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# Linux/macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 複製儲存庫

```bash
git clone https://github.com/charles1018/NemoScribe.git
cd NemoScribe
```

### 3. 安裝相依套件

```bash
uv sync --python 3.12
```

目前 lockfile 會將 NeMo ASR 解到穩定版 `nemo-toolkit[asr]` 3.1 主線（含 Lightning 2.6.6、Hydra Core 1.3.8、OmegaConf 2.3.0），並使用 PyTorch 2.15 CUDA 13.2 wheels。NeMo 敏感相依套件鎖在已驗證的 Transformers 5.x、NumPy 2.x 與 ONNX 1.23 主線。

### 4. 設定 CUDA（強烈建議）

**強烈建議啟用 GPU 加速**以獲得合理的轉錄速度。本專案已預先設定在支援的 Linux/Windows 系統安裝 CUDA 13.2 PyTorch wheel，GPU 使用者只需執行 `uv sync --python 3.12`。

> **注意**：PyTorch 2.15 提供 CUDA 12.6、13.0 與 13.2 wheels；CUDA 13.2 與目前 NeMo Speech 3.1 的 CUDA 主線一致。最新矩陣請參考 [PyTorch Get Started](https://pytorch.org/get-started/locally/)。

如需使用不同的 CUDA 版本，請修改 `pyproject.toml`：

**CUDA 13.2（預設，建議）：**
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

**CUDA 13.0：**
```toml
[[tool.uv.index]]
name = "pytorch"
url = "https://download.pytorch.org/whl/cu130"
explicit = true
```

**CUDA 12.6：**
```toml
[[tool.uv.index]]
name = "pytorch"
url = "https://download.pytorch.org/whl/cu126"
explicit = true
```

然後重新同步：
```bash
uv sync
```

### Fedora 環境說明

- **NVIDIA 驅動與 CUDA**：請從 RPM Fusion（`nonfree`）安裝專有 NVIDIA 驅動與 CUDA 使用者空間函式庫（例如 `akmod-nvidia` 與 `xorg-x11-drv-nvidia-cuda`），並以 `nvidia-smi` 確認 GPU 正常偵測。由於 PyTorch `cu132` wheel 已內含 CUDA 執行期函式庫，僅執行推論時不需要另外安裝系統級 CUDA Toolkit。
- **Python 3.12**：新版 Fedora 內建的系統 Python 版本較新（例如 Fedora 45 為 Python 3.15）。執行 `uv sync --python 3.12` 時，`uv` 會自動下載並使用受管理的 Python 3.12，不會影響系統 Python。
- **已驗證環境**：已於 Fedora 45（RTX 3070 Laptop GPU、NVIDIA 驅動 `620.85.02`、RPM Fusion `ffmpeg 9.0.3`、`uv`、Python 3.12.16、PyTorch `2.15.0+cu132`、NeMo Speech `3.1.0`）驗證通過 `check_cuda.py`、23 項單元測試與多段 GPU 轉錄（含 `ab_test.vad=true` 與 `decoding.use_cuda_graph_decoder=true`）。

### 選用：LLM 後處理

啟用 AI 字幕修正功能（修正人名、專有名詞）：

```bash
uv sync --extra llm
```

然後建立 `.env` 檔案並設定 API 金鑰：
```bash
cp .env.example .env
# 編輯 .env：OPENAI_API_KEY=sk-... 或 ANTHROPIC_API_KEY=sk-ant-...
```

### 5. 驗證設定

```bash
uv run python scripts/check_cuda.py
# 預期輸出：CUDA available: True
```

## 🚀 快速開始

```bash
# 基本用法
uv run nemoscribe video_path="video.mp4"

# 啟用 VAD（適合背景較吵的音訊，但不一定永遠最好）
uv run nemoscribe video_path="video.mp4" vad.enabled=true

# 同時產生 VAD 與 no-VAD 候選字幕（不確定時建議使用）
uv run nemoscribe video_path="video.mp4" ab_test.vad=true

# 批次處理
uv run nemoscribe video_dir=/path/to/videos/ output_dir=/path/to/subtitles/
```

> **📖 進階調校：** 針對不同場景（戲劇、新聞、技術教學）的最佳參數設定，請參考 [TUNING_GUIDE.zh-TW.md](docs/TUNING_GUIDE.zh-TW.md)。

## 🎯 使用範例

### 字幕格式設定

```bash
uv run nemoscribe video_path=video.mp4 \
  subtitle.max_chars_per_line=32 \
  subtitle.max_segment_duration=3.0 \
  subtitle.word_gap_threshold=0.5

# 停用字詞間隙分割
uv run nemoscribe video_path=video.mp4 subtitle.word_gap_threshold=null
```

### 裝置與精度設定

```bash
# 強制使用 CPU
uv run nemoscribe video_path=video.mp4 cuda=-1

# 指定 GPU
uv run nemoscribe video_path=video.mp4 cuda=0

# 強制使用 float32 精度
uv run nemoscribe video_path=video.mp4 compute_dtype=float32
```

### VAD 設定

```bash
# 啟用 VAD 與智慧分段
uv run nemoscribe video_path=video.mp4 \
  vad.enabled=true \
  audio.smart_segmentation=true

# 調整 VAD 靈敏度（戲劇/電影最佳化設定）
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

2026-05-05 以 Chicago Fire S12E01 + NeMo 2.7.3 實測，`compute_dtype=float32` 與 `decoding.rnnt_fused_batch_size=0` 仍是在 RTX 3070 Laptop GPU 上穩定的 CUDA 設定。這個樣本中 no-VAD 的內容略完整於 VAD，因此不確定時建議使用 `ab_test.vad=true`，不必手動跑兩次指令。

2026-08-12 升級至 NeMo Speech 3.0 後，已在同級 GPU 重新驗證預設路徑，以及 `float32` + VAD + `rnnt_fused_batch_size=0` 高風險路徑；兩者在 smoke sample 都產生內容相同且時間單調遞增的字幕。

2026-11-13 以完整一集重新驗證（Chicago Fire S12E01，42 分鐘；NeMo Speech 3.0、PyTorch 2.13/CUDA 13.2、RTX 3070 Laptop GPU）：NeMo 的 CUDA graph 解碼器每次都以 `CUDA error: an illegal memory access` 中止整個行程，即使加上 `compute_dtype=float32` + `rnnt_fused_batch_size=0` 也一樣——該選項從未控制 CUDA graphs。NemoScribe 預設停用 CUDA graph 解碼器（`decoding.use_cuda_graph_decoder=false`）；停用後預設、VAD 與 `ab_test.vad=true` 三種執行都能完成，速度約 160x realtime，且在短樣本上與 CUDA graph 解碼器的輸出完全相同。本文指令中的 `rnnt_fused_batch_size=0` 無害，但已不再需要。

2026-12-19 升級至 NeMo Speech 3.1.0 後，上游 PR `#16330` 已修復由 `torch.cuda.empty_cache()` 觸發的 CUDA graph 解碼器崩潰根因。於 RTX 3070 Laptop GPU（PyTorch 2.15/CUDA 13.2）實測 927 秒多段音訊（4 段與 10 段，涵蓋 `bfloat16` 與 `float32` + VAD），啟用 `decoding.use_cuda_graph_decoder=true` 皆可順利完成，速度約 150–179x realtime（較 PyTorch 解碼器快約 2 倍），且 SRT 輸出位元組完全一致。為保守起見，預設仍維持 `decoding.use_cuda_graph_decoder=false`，需要更高速解碼時可手動加上 `decoding.use_cuda_graph_decoder=true`。

### VAD A/B 測試

```bash
uv run nemoscribe video_path=video.mp4 \
  output_path=tmp_outputs/video.srt \
  compute_dtype=float32 \
  decoding.rnnt_fused_batch_size=0 \
  ab_test.vad=true
```

這會用同一組 ASR 設定同時寫出 `video.vad.srt` 與 `video.no_vad.srt`，適合想比較候選字幕、但不想手動跑兩次指令的情境。VAD 對背景較吵的音訊可減少幻覺；no-VAD 則可能在收音乾淨的戲劇/電影中保留更多對話。

### ITN（逆文字正規化）

```bash
# 啟用 ITN（需要 nemo_text_processing）
uv run nemoscribe video_path=video.mp4 postprocessing.enable_itn=true

# 針對有自動大寫的模型
uv run nemoscribe video_path=video.mp4 \
  postprocessing.enable_itn=true \
  postprocessing.itn_input_case=cased

# 安裝 ITN 相依套件
uv sync --extra itn
```

**ITN 範例：**
- `"twenty five dollars"` → `"$25"`
- `"january first twenty twenty five"` → `"January 1, 2025"`
- `"three point one four"` → `"3.14"`
- `"the meeting is at ten thirty am"` → `"the meeting is at 10:30 a.m."`

### LLM 後處理

使用 LLM 修正轉錄錯誤（人名、專有名詞）：

```bash
# 使用 OpenAI GPT-5.4 mini（預設 provider 與模型；低成本）
uv run nemoscribe video_path=video.mp4 \
  vad.enabled=true \
  llm_postprocess.enabled=true

# 使用 Anthropic Claude Sonnet 5（provider 與 model 都要指定）
uv run nemoscribe video_path=video.mp4 \
  vad.enabled=true \
  llm_postprocess.enabled=true \
  llm_postprocess.provider=anthropic \
  llm_postprocess.model=claude-sonnet-5
```

提供商價格會變動，實際成本也取決於字幕段落數。大量批次處理前，請先查看官方價格頁。

**修正範例：**
- 人名：`"Alias of us"` → `"Kylie Estevez"`、`"Herman"` → `"Herrmann"`
- 專有名詞與技術用語
- 同音異字：`their/there`、`to/too`

**已知限制：**
- 約 10% 的字幕段落可能被過度修正（多為輕微變動）
- 語意錯誤仍具挑戰性
- 需要 API 金鑰與網路連線

### 效能測量

```bash
uv run nemoscribe video_path=video.mp4 performance.calculate_rtfx=true
# 範例輸出：RTFx=15.2x realtime (transcribed 600s in 39.5s)
```

## 🔧 設定參考

### 主要選項

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `video_path` | - | 輸入影片檔案路徑 |
| `video_dir` | - | 包含影片的目錄路徑 |
| `output_path` | 自動 | 輸出 SRT 檔案路徑 |
| `output_dir` | 自動 | 批次處理的輸出目錄 |
| `pretrained_name` | `nvidia/parakeet-tdt-0.6b-v2` | 預訓練 ASR 模型 |
| `model_path` | - | 本機 .nemo 檢查點路徑 |
| `cuda` | 自動 | CUDA 裝置 ID（None=自動，負數=CPU）|
| `compute_dtype` | 自動 | `float32`、`bfloat16` 或 `float16` |
| `overwrite` | true | 覆寫現有 SRT 檔案 |

### 字幕格式設定 (`subtitle.*`)

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `max_chars_per_line` | 42 | 每行字幕最大字元數 |
| `max_segment_duration` | 5.0 | 每個字幕片段最大秒數 |
| `word_gap_threshold` | 0.8 | 字詞間隙 >= 此值時建立新片段（秒）|

### 音訊處理 (`audio.*`)

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `sample_rate` | 16000 | ASR 音訊取樣率 |
| `max_chunk_duration` | 300.0 | 最大分段大小（5 分鐘，適合 8GB GPU）|
| `chunk_overlap` | 2.0 | 分段間重疊（秒）|
| `smart_segmentation` | true | 使用基於 VAD 的最佳分割點 |
| `min_silence_for_split` | 0.3 | 分割點的最小靜音時長 |
| `prefer_longer_silence` | true | 優先在較長的靜音處分割 |

### VAD 設定 (`vad.*`)

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `enabled` | false | 啟用語音活動偵測 |
| `model` | `vad_multilingual_frame_marblenet` | NeMo registry 模型名稱或可信任的本機 `.nemo` 路徑（拒絕 `.ckpt`）|
| `onset` | 0.3 | 語音偵測起始門檻值 (0-1) |
| `offset` | 0.3 | 語音偵測結束門檻值 (0-1) |
| `pad_onset` | 0.2 | 語音片段前 padding（秒）|
| `pad_offset` | 0.2 | 語音片段後 padding（秒）|
| `min_duration_on` | 0.2 | 最小語音片段時長 |
| `min_duration_off` | 0.2 | 合併的最小非語音間隙 |

### 解碼最佳化 (`decoding.*`)

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `rnnt_fused_batch_size` | -1 | Joint fused batch size（<=0 停用 fused 步驟）。不控制 CUDA graphs |
| `use_cuda_graph_decoder` | false | NeMo CUDA graph greedy 解碼器。為保守起見預設停用（NeMo 3.1.0 已修復 `empty_cache()` 崩潰；手動設為 `true` 可快約 2 倍且輸出一致）|
| `rnnt_timestamp_type` | "all" | 時間戳記類型："char"、"word"、"segment"、"all" |
| `ctc_timestamp_type` | "all" | CTC 時間戳記類型 |
| `segment_separators` | `[".", "?", "!"]` | 在標點符號處分割片段 |
| `segment_gap_threshold` | None | 正整數（單位：幀）；當詞間隔過大時分割片段，且可與 `segment_separators` 同時使用 |

內部會把 NemoScribe 的 `segment_separators` 對應到目前 NeMo decoding config 支援的欄位名稱，包含新版正拼字 `segment_separators` 與歷史拼字 `segment_seperators`。

### 後處理 (`postprocessing.*`)

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `enable_itn` | false | 啟用逆文字正規化 |
| `itn_lang` | "en" | ITN 語言 |
| `itn_input_case` | "lower_cased" | 輸入大小寫："lower_cased" 或 "cased" |

### A/B 測試 (`ab_test.*`)

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `vad` | false | 同時產生 `.vad.srt` 與 `.no_vad.srt` 候選字幕 |

### LLM 後處理 (`llm_postprocess.*`)

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `enabled` | false | 啟用 LLM 字幕修正 |
| `provider` | "openai" | LLM 提供商："openai" 或 "anthropic" |
| `model` | "gpt-5.4-mini" | 模型名稱（依提供商而異；更換 `provider` 時必須一併指定）|
| `api_key` | None | API 金鑰（None = 從環境變數讀取）|
| `batch_size` | 20 | 每次 LLM 請求的字幕段落數 |
| `max_retries` | 3 | 每批次最大驗證/重試次數 |
| `timeout` | 30 | API 請求逾時（秒）|

### 效能 (`performance.*`)

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `calculate_rtfx` | false | 計算即時係數 (RTFx) |
| `warmup_steps` | 1 | 計時前的暖機迭代次數 |

### 日誌 (`logging.*`)

| 選項 | 預設值 | 說明 |
|------|--------|------|
| `verbose` | false | 顯示所有 NeMo 內部日誌（除錯用）|
| `suppress_repetitive_logs` | true | 在分段處理期間抑制重複的 NeMo 日誌 |

## 🤖 建議模型

| 模型 | 速度 | 準確度 | 特色 |
|------|------|--------|------|
| `nvidia/parakeet-tdt-0.6b-v2` | 快 | **最佳（英文）** | **預設**。WER 1.69%，自動標點 |
| `nvidia/parakeet-tdt-0.6b-v3` | 快 | 優秀 | 多語言（25 種語言），自動語言偵測 |
| `nvidia/parakeet-tdt-1.1b` | 中等 | 最佳 | 最高準確度，無自動標點 |
| `nvidia/parakeet-ctc-1.1b` | 最快 | 良好 | 推論速度最快 |
| `nvidia/canary-1b-v2` | 中等 | 良好 | 多語言，支援翻譯 |

### 模型選擇指南

- **英文字幕**：`parakeet-tdt-0.6b-v2`（預設，開箱即用體驗最佳）
- **多語言**：`parakeet-tdt-0.6b-v3`（25 種語言，自動偵測）
- **最高準確度**：`parakeet-tdt-1.1b`（最低 WER，但無標點）
- **最快速度**：`parakeet-ctc-1.1b`
- **翻譯功能**：`canary-1b-v2`（25 種語言，轉錄 + 翻譯）

> **注意**：`parakeet-tdt-1.1b` 產生的輸出為無標點的小寫文字。程式會自動使用字詞級時間戳記來產生細緻的字幕。

> **模型已知限制**：`parakeet-tdt-0.6b-v2` 可能會漏掉重複的字詞與 false starts（口吃、不流暢語）——這是相較 1.1b 模型的已知退化（[官方討論 #8](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/discussions/8)）。若需要逐字保留結巴或重複的台詞，請考慮改用 `parakeet-tdt-1.1b`。

> **提示**：不需 GPU 也可以透過 [build.nvidia.com](https://build.nvidia.com/nvidia/parakeet-tdt-0_6b-v2) 的免費 hosted API 試用預設模型。

## 🎵 長音訊支援

程式使用**音訊分段**來處理任意長度的影片：

- 自動將長音訊分割成較小的分段（預設：5 分鐘）
- 分段間重疊（預設：2 秒）以確保邊界準確
- 自動合併所有分段的字幕，處理重複內容
- 長音訊注意力調校由 `audio.long_audio_threshold` 控制（預設停用；調低數值即可啟用）

**GPU 記憶體建議：**

| GPU VRAM | `max_chunk_duration` |
|----------|---------------------|
| 8GB | 120–300（預設 300）|
| 16GB | 600 |
| 24GB+ | 0（不分段）|

> **注意**：8GB GPU 搭配 `compute_dtype=float32` 時，對話密集的內容可能在預設 300 秒下發生 OOM——智慧分段可能產生較長的連續語音 chunk（已在 RTX 3070 8GB 上以 Yellowstone S03E01 實測確認）。若遇到 `CUDA out of memory`，請設定 `audio.max_chunk_duration=120`。

## 🕐 時間戳記優先順序

程式按以下優先順序取得時間戳記：

1. **片段級**：直接從模型取得片段時間戳記（最準確）
2. **字詞級**：依行長/時長/間隙分組的字詞時間戳記
3. **備援**：當無時間戳記時，依語速估算（約 150 字/分鐘）

> **自動備援**：若平均片段長度超過 `max_segment_duration * 2`（例如無標點的模型），程式會自動切換至字詞級時間戳記。

## 📁 專案結構

```
nemoscribe/
├── __init__.py        # 套件入口，版本資訊
├── __main__.py        # python -m nemoscribe 支援
├── cli.py             # CLI 解析與入口點
├── config.py          # 所有 dataclass 設定
├── audio.py           # 音訊處理 (ffmpeg)
├── vad.py             # 語音活動偵測
├── transcriber.py     # ASR 模型與轉錄
├── srt.py             # SRT 格式化與輸出
├── postprocess.py     # ITN、片段合併
├── llm_postprocess.py # LLM 字幕修正
└── log_utils.py       # 日誌過濾
```

## 📹 支援的影片格式

`.mp4`、`.mkv`、`.avi`、`.mov`、`.webm`、`.m4v`

## 📝 輸出範例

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

## 🧪 測試

```bash
# 執行所有測試
uv run python tests/test_improvements.py

# 執行特定測試
uv run python tests/test_improvements.py --test vad
uv run python tests/test_improvements.py --test itn
uv run python tests/test_improvements.py --test segmentation
uv run python tests/test_improvements.py --test metrics

# 可用測試：baseline, vad, itn, decoding, nemo_api, segmentation, merging, performance, ab_test, metrics, srt, srt_edge, path, cli, cli_list, llm, llm_cli, llm_validation, llm_parsing, llm_fallback, llm_validation_fallback, llm_response, full
```

### 測試涵蓋範圍

- **baseline_config**：預設設定的向下相容性
- **vad_config**：VAD 設定正確性
- **itn_functions**：ITN 正規化功能
- **decoding_config**：解碼設定（CUDA graph 解碼器開關、分段設定）
- **nemo_api_compatibility**：NeMo 解碼設定別名相容性
- **smart_segmentation**：智慧分段邏輯
- **segment_merging**：重疊片段合併與分塊邊界合併（僅合併跨越分塊邊界的重複片段）
- **performance_config**：效能設定
- **ab_test_config**：VAD A/B 測試設定與輸出路徑輔助函式
- **quality_metrics**：WER/CER 計算
- **srt_formatting**：SRT 格式化
- **srt_edge_cases**：SRT 邊界情況處理（空片段、特殊字元）
- **path_validation**：路徑驗證與安全檢查
- **cli_config_override**：CLI 設定覆寫功能
- **llm_config**：LLM 後處理設定預設值
- **llm_cli_override**：LLM CLI 參數覆寫
- **llm_validation**：批次結果相似度驗證
- **llm_parsing**：JSON 回應解析與 prompt 建構
- **llm_fallback**：停用或無 API 金鑰時的優雅降級
- **llm_validation_fallback**：無效的 LLM 修正會回退到原始批次內容
- **llm_response_handling**：供應商回應解析（thinking 區塊、空回應）與請求參數
- **full_config**：完整設定組合

## 📊 品質指標

使用 NeMo 官方工具計算轉錄品質：

```python
from tests.test_improvements import calculate_transcription_quality

result = calculate_transcription_quality(
    hypothesis="transcribed text",
    reference="ground truth text"
)
print(f"WER: {result['wer']:.2%}")
print(f"CER: {result['cer']:.2%}")
```

輸出包含：`wer`、`cer`、`insertion_rate`、`deletion_rate`、`substitution_rate`

## 🆘 疑難排解

### CUDA 記憶體不足

減少分段大小：
```bash
uv run nemoscribe video_path=video.mp4 audio.max_chunk_duration=180.0
```

### 時間戳記不準確

使用支援時間戳記的模型（建議 `parakeet-tdt-*`）並調整分段參數：
```bash
uv run nemoscribe video_path=video.mp4 \
  subtitle.max_segment_duration=3.0 \
  subtitle.word_gap_threshold=0.5
```

### 模型下載緩慢

模型會在首次使用時自動從 HuggingFace/NGC 下載。對於網路較慢的情況：
```bash
# 使用 HuggingFace 鏡像（中國大陸）
export HF_ENDPOINT=https://hf-mirror.com
```

## ❓ 常見問題

**NemoScribe 和 OpenAI Whisper 有什麼不同？**
NemoScribe 使用 NVIDIA NeMo 的 Parakeet-TDT 模型，在 HuggingFace Open ASR Leaderboard 的英文詞錯誤率（WER）排名上優於 Whisper-large-v3，模型更小、速度更快（GPU 上可達約 240 倍即時速度）。Whisper 開箱即用支援較多語言；但若是英文影片字幕，Parakeet-TDT 通常能以更少的運算時間得到更好的準確度，並原生支援字詞級時間戳記。

**可以離線使用嗎？**
可以。模型首次下載完成後，轉錄完全在本機離線執行。只有選用的 LLM 後處理步驟需要網路連線。

**可以產生英文以外的字幕嗎？**
可以——透過 `pretrained_name=...` 切換至 `nvidia/parakeet-tdt-0.6b-v3`（25 種語言，自動偵測）或 `nvidia/canary-1b-v2`（轉錄 + 翻譯）。

**一定要有 GPU 嗎？**
強烈建議使用支援 CUDA 的 NVIDIA GPU（8GB VRAM 即足夠）。CPU 模式（`cuda=-1`）可以運作，但速度慢很多。

## 🤝 貢獻指南

歡迎貢獻！請隨時提交 Pull Request。

1. 在 [github.com/charles1018/NemoScribe](https://github.com/charles1018/NemoScribe) Fork 此儲存庫
2. 建立您的功能分支（`git checkout -b feature/amazing-feature`）
3. 提交您的變更（`git commit -m 'Add some amazing feature'`）
4. 推送到分支（`git push origin feature/amazing-feature`）
5. 開啟 Pull Request

如需回報問題或提出功能建議，請[開啟 Issue](https://github.com/charles1018/NemoScribe/issues)。

## 📄 授權條款

本專案採用 MIT 授權條款 - 詳見 [LICENSE](LICENSE) 檔案。

## 🙏 致謝

NemoScribe 建構於以下開源專案之上：

- **[NVIDIA NeMo Speech](https://github.com/NVIDIA-NeMo/Speech)** - ASR、TTS 與音訊處理工具包（Apache 2.0 授權）
- **[Parakeet-TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)** - NVIDIA 最先進的 ASR 模型（CC-BY-4.0 授權）

感謝 NVIDIA 將這些優秀的工具和模型提供給社群。

## 📚 參考資源

### 模型資源

| 資源 | 說明 |
|------|------|
| [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | 預設模型，架構與最佳實踐 |
| [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | 多語言版本，25 種語言 |
| [nvidia/canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2) | 多語言並支援翻譯 |
| [HuggingFace Space 示範](https://huggingface.co/spaces/nvidia/parakeet-tdt-0.6b-v2) | 官方示範，包含長音訊處理 |

### NeMo 框架參考

| 檔案路徑 | 說明 |
|----------|------|
| `examples/asr/transcribe_speech.py` | 主要架構參考 |
| `nemo/collections/asr/parts/utils/transcribe_utils.py` | 核心工具：`get_inference_device()`、`get_inference_dtype()` |
| `nemo/collections/asr/parts/utils/rnnt_utils.py` | `Hypothesis` 類別，時間戳記資料結構 |

### 關鍵實作細節

**長音訊最佳化**（來自 HuggingFace Space）：
```python
# 對於 >8 分鐘的音訊，切換到局部注意力以提高記憶體效率
model.change_attention_model("rel_pos_local_attn", [256, 256])
model.change_subsampling_conv_chunking_factor(1)  # 1 = 自動選擇
```

**時間戳記資料結構**（來自 `Hypothesis`）：
```python
{
    'segment': [{'start': float, 'end': float, 'segment': str}, ...],
    'word': [{'start': float, 'end': float, 'word': str}, ...],
    'char': [...]  # 字元級時間戳記
}
```

### 文件

- [NeMo Speech 文件](https://docs.nvidia.com/nemo/speech/latest/)
- [NeMo Speech GitHub 儲存庫](https://github.com/NVIDIA-NeMo/Speech)
- [Parakeet 模型卡](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/parakeet-tdt-0.6b-v2)

---

<div align="center">

**如果 NemoScribe 為你節省了時間，請給個 ⭐ —— 這能幫助更多人找到這個專案！**

*NemoScribe — 為每個人打造的自動字幕產生、影片轉錄與語音轉文字工具。*

</div>
