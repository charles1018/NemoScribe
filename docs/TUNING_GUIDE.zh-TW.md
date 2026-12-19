# parakeet-tdt-0.6b-v2 模型最佳化參數指南 (Parakeet-TDT)

[English](TUNING_GUIDE.md) | **繁體中文**

這份指南旨在幫助使用者透過調整 **NVIDIA NeMo (Parakeet-TDT)** 模型的參數，產出品質超越一般市面 GUI 工具的 AI 字幕。

經過實測驗證，使用本指南建議的參數，能有效解決 AI 字幕常見的**幻覺（無中生有）**、**人名聽錯**以及**斷句破碎**等問題。

> **📋 前置條件：** 使用前請先完成 NemoScribe 安裝，詳見 [README.zh-TW.md](../README.zh-TW.md)。

---

## 📑 目錄

- [⚡ 快速開始](#-快速開始懶人包)
- [🏆 核心策略](#-核心策略為什麼需要調整)
- [🎬 場景 A：戲劇與電影](#-場景-a戲劇與電影-dramamovie)
- [📰 場景 B：新聞與訪談](#-場景-b新聞與訪談-newsinterview)
- [💻 場景 C：技術教學與解說](#-場景-c技術教學與解說-techtutorial)
- [🔧 通用基礎參數](#-通用基礎參數-base-config)
- [🤖 LLM 後處理](#-llm-後處理-llm-post-processing)
- [⚡ 批次處理指令](#-批次處理指令-batch-processing)
- [❓ 常見問題 FAQ](#-常見問題-faq)

---

## ⚡ 快速開始（懶人包）

**第一次使用？先產生 VAD / no-VAD 兩個候選版本：**

```bash
uv run nemoscribe \
    video_path="您的影片.mp4" \
    output_path="輸出字幕.srt" \
    compute_dtype=float32 \
    decoding.rnnt_fused_batch_size=0 \
    decoding.segment_gap_threshold=20 \
    ab_test.vad=true
```

這會輸出 `輸出字幕.vad.srt` 與 `輸出字幕.no_vad.srt`。先挑比較順的一版；想要更精確的結果，再根據影片類型參考下方的場景設定。

---

## 🏆 核心策略：為什麼需要調整？

一般的 AI 字幕工具通常使用「預設值」，這就像是用一把粗糙的篩子去濾沙。我們的策略是：
1.  **比較 VAD 與 no-VAD**：VAD 可過濾雜訊與降低幻覺，但也可能切掉細微對話；no-VAD 對收音乾淨的戲劇/電影可能更完整。
2.  **縮短切分長度 (Chunking)**：讓 AI 每分鐘「刷新」一次大腦，保持專注力。
3.  **優化時間軸邏輯**：強制 AI 輸出完整的句子時間點。

---

## 🎬 場景 A：戲劇與電影 (Drama/Movie)
**適用：** 美劇、電影、動漫。
**特徵：** 背景音複雜、語速快、有呼救聲/氣音/低語。

### 🏆 推薦流程（先比較候選版本）

戲劇/電影場景不應假設 VAD 永遠最好。建議先用同一組 ASR 設定產生 VAD 與 no-VAD 兩個候選版本，再選較自然的一版：

```bash
uv run nemoscribe \
    video_path="您的影片.mkv" \
    output_path="輸出字幕.srt" \
    compute_dtype=float32 \
    decoding.rnnt_fused_batch_size=0 \
    decoding.segment_gap_threshold=20 \
    ab_test.vad=true
```

這會輸出：

```text
輸出字幕.vad.srt
輸出字幕.no_vad.srt
```

VAD 版本常見優點：
- 背景音、音樂、沉默較多時，可減少「無中生有」的字幕
- 切分點更傾向落在靜音處

no-VAD 版本常見優點：
- 收音乾淨時，可能保留更多短句與細微對話
- 避免 VAD 誤判造成漏字

### VAD 候選參數

若您決定使用 VAD，以下是戲劇/電影場景可嘗試的 VAD 候選參數：

```bash
uv run nemoscribe \
    video_path="您的影片.mkv" \
    output_path="輸出字幕.srt" \
    compute_dtype=float32 \
    vad.enabled=true \
    vad.model="vad_multilingual_frame_marblenet" \
    vad.onset=0.2 \
    vad.offset=0.1 \
    vad.min_duration_on=0.1 \
    vad.min_duration_off=0.05 \
    vad.pad_onset=0.1 \
    vad.pad_offset=0.1 \
    vad.filter_speech_first=false \
    audio.max_chunk_duration=60 \
    audio.smart_segmentation=true \
    decoding.rnnt_fused_batch_size=0 \
    decoding.segment_gap_threshold=20
```

這組 VAD 參數能處理以下問題：
- **幻覺問題**：AI 在靜音或背景音樂處「無中生有」產生不存在的對話
- **遺漏問題**：細微的呼救聲、低語、氣音被忽略
- **斷句破碎**：一句話被切成多段不完整的字幕

> **Chicago Fire 實測（2026-05-05）**：以 `Chicago Fire S12E01`、RTX 3070 Laptop GPU、NeMo 2.7.3 實跑，穩定可重現的 CUDA 組合為 `compute_dtype=float32` + `decoding.rnnt_fused_batch_size=0`。在這個樣本中，no-VAD 版本的字幕段數與詞數略高，粗略 WER 也略低；VAD 版本則仍能保持長段落控制與降低背景音風險。因此建議一般使用者先跑 `ab_test.vad=true`。

> **NeMo Speech 3.0 smoke 驗證（2026-08-12）**：在 RTX 3070 Laptop GPU 搭配 PyTorch 2.13/CUDA 13.2，預設路徑與 `float32` + VAD + `rnnt_fused_batch_size=0` 路徑皆能完成；兩者輸出文字相同，時間戳記也維持單調遞增。
>
> **完整一集重新驗證（2026-11-13）**：Chicago Fire S12E01，42 分鐘；NeMo Speech 3.0、PyTorch 2.13/CUDA 13.2、RTX 3070 Laptop GPU：NeMo 的 CUDA graph 解碼器每次都以 `CUDA error: an illegal memory access` 中止整個行程，即使加上 `compute_dtype=float32` + `rnnt_fused_batch_size=0` 也一樣——該選項從未控制 CUDA graphs。NemoScribe 預設停用 CUDA graph 解碼器（`decoding.use_cuda_graph_decoder=false`）；停用後預設、VAD 與 `ab_test.vad=true` 三種執行都能完成，速度約 160x realtime，且在短樣本上與 CUDA graph 解碼器的輸出完全相同。本文指令中的 `rnnt_fused_batch_size=0` 無害，但已不再需要。
>
> **NeMo Speech 3.1.0 驗證（2026-12-19）**（RTX 3070 Laptop GPU、PyTorch 2.15/CUDA 13.2）：上游 PR `#16330` 已修復 CUDA graph 解碼器在 `torch.cuda.empty_cache()` 後崩潰的根因。927 秒多段實測（4 段與 10 段，含 `bfloat16` 與 `float32` + VAD）在 `decoding.use_cuda_graph_decoder=true` 下皆順利完成，速度約 150–179x realtime（約快 2 倍）且輸出位元組完全一致。預設仍保守維持 `false`，需要更快速度時可手動開啟 `decoding.use_cuda_graph_decoder=true`。

> **注意**：`decoding.rnnt_timestamp_type="all"` 和 `decoding.segment_separators=[".", "?", "!"]` 為預設值，無需手動設定。Chicago Fire 實測中，`segment_gap_threshold=20` 會在保留標點分段的前提下，進一步補切過長段落。

### 參數詳解
| 參數 | 推薦值 | 原因 |
| :--- | :--- | :--- |
| `vad.onset` | `0.2` | **經測試驗證最佳值**。平衡靈敏度與準確度，WER 最低且時間戳記最準確。 |
| `vad.offset` | `0.1` | **較低的結束門檻**。確保捕捉完整語句結尾。 |
| `vad.min_duration_on` | `0.1` | 保留極短促的發音，低於 0.1 秒通常是雜訊。 |
| `vad.min_duration_off` | `0.05` | **防止對話合併**。預設 0.2s 會將短停頓（如對話間的換氣）合併，造成 40+ 秒的超長片段。降至 0.05 可改善 35%。 |
| `vad.pad_onset` | `0.1` | 從預設 0.2 降低，減少段落前的 padding，避免重疊。 |
| `vad.pad_offset` | `0.1` | 從預設 0.2 降低，減少段落後的 padding，避免重疊。 |
| `vad.filter_speech_first` | `false` | **不強行過濾**。避免誤刪背景吵雜的對話。 |
| `compute_dtype` | `float32` | **Chicago Fire 實測穩定值**。在這台 RTX 3070 Laptop GPU 上比 `bfloat16` 更穩定。 |
| `decoding.rnnt_fused_batch_size` | `0` | 舊設定，為了可重現性而保留。它**不會**關閉 CUDA graphs；CUDA graph 解碼器現在預設停用（`decoding.use_cuda_graph_decoder=false`），這才是真正避免 CUDA illegal memory access 的設定。 |
| `decoding.segment_separators` | `[".", "?", "!"]` | **標點分割**。在句子結尾處分割段落，避免超長字幕。 |
| `decoding.segment_gap_threshold` | `20` | **Chicago Fire 實測最佳值**。最長字幕從 30.48s 降到 12.48s；`15/10` 沒有再降低最長段。 |
| `postprocessing.enable_itn` | `false` | 戲劇對白通常不需要將數字轉為阿拉伯數字。 |

### 效果展示

使用推薦參數前後的差異：

| 問題類型 | ❌ 優化前 | ✅ 優化後 |
| :--- | :--- | :--- |
| 幻覺 | 靜音處出現 "Thank you for watching" | 正確保持靜音，無多餘文字 |
| 遺漏 | 背景中的 "Help!" 呼救聲被忽略 | 成功捕捉到細微的呼救聲 |
| 斷句 | "I can't" / "believe this" (分成兩段) | "I can't believe this." (完整一句) |

---

## 📰 場景 B：新聞與訪談 (News/Interview)
**適用：** 新聞報導、攝影棚訪談、紀錄片。
**特徵：** 收音清晰、語速穩定、背景乾淨。

### 參數詳解
| 參數 | 推薦值 | 原因 |
| :--- | :--- | :--- |
| `vad.onset` | `0.5` | **標準門檻**。過濾掉主播的換氣聲、翻紙聲。 |
| `vad.min_duration_on` | `0.2` | 語句通常完整，不需要抓短音。 |
| `vad.filter_speech_first` | `true` | **開啟過濾**。讓主要人聲更純淨。 |
| `postprocessing.enable_itn` | `true` | **必開**。將 "January first" 自動轉為 "Jan 1st"。 |

**新聞/訪談專用指令範例：**
```bash
uv run nemoscribe \
    video_path="您的新聞影片.mp4" \
    output_path="您的新聞字幕.srt" \
    vad.enabled=true \
    vad.model="vad_multilingual_frame_marblenet" \
    vad.onset=0.5 \
    vad.offset=0.1 \
    vad.min_duration_on=0.2 \
    vad.filter_speech_first=true \
    audio.max_chunk_duration=60 \
    audio.smart_segmentation=true \
    postprocessing.enable_itn=true
```

---

## 💻 場景 C：技術教學與解說 (Tech/Tutorial)
**適用：** 程式教學、AI 模型解說、軟體操作演示。
**特徵：** 充滿版本號/參數/埠號、講者會有操作時的停頓、居家錄音環境。

### 核心策略：
技術影片最怕把 "Windows Eleven" 寫成單字。此模式專注於**數字格式化**與**保留思考停頓**。

| 參數 | 推薦值 | 原因 |
| :--- | :--- | :--- |
| `vad.onset` | `0.3` | **中庸設定**。比新聞靈敏一點，避免切掉講者思考後的發語詞（如 "呃... 然後我們..."），但又不至於錄下鍵盤聲。 |
| `vad.offset` | `0.2` | 稍微延後切斷，適應邊想邊講的節奏。 |
| `postprocessing.enable_itn` | `true` | **絕對核心！** 這是看懂教學的關鍵。<br>效果：<br>❌ "Python three point ten"<br>✅ "Python 3.10"<br>❌ "Port eight thousand eighty"<br>✅ "Port 8080" |
| `audio.max_chunk_duration` | `60` | 維持 60 秒，避免長篇大論導致的飄移。 |

**技術教學專用指令範例：**
```bash
uv run nemoscribe \
    video_path="您的教學影片.mp4" \
    output_path="您的教學字幕.srt" \
    vad.enabled=true \
    vad.model="vad_multilingual_frame_marblenet" \
    vad.onset=0.3 \
    vad.offset=0.2 \
    vad.min_duration_on=0.1 \
    vad.filter_speech_first=true \
    audio.max_chunk_duration=60 \
    audio.smart_segmentation=true \
    postprocessing.enable_itn=true
```

---

## 🔧 通用基礎參數 (Base Config)

無論哪種場景，以下參數建議作為基礎設定：

| 參數 | 推薦值 | 影響 |
| :--- | :--- | :--- |
| `audio.max_chunk_duration` | `60` | 強制每 60 秒切一段，避免模型疲勞。 |
| `audio.smart_segmentation` | `true` | 聰明地在靜音處切分。 |
| `vad.model` | `vad_multilingual_frame_marblenet` | 使用 NeMo registry 模型或可信任的本機 `.nemo` 封存檔；系統會拒絕 Lightning `.ckpt` 路徑。 |
| `decoding.rnnt_timestamp_type` | `"all"` | 輸出所有時間戳記類型（預設值）。配合 segment_separators 使用效果最佳。 |
| `decoding.segment_separators` | `[".", "?", "!"]` | 在標點處分割段落（預設值）。**已驗證**：可將長段落從 46.96s 降至 11.28s。設為空清單可停用。 |
| `decoding.segment_gap_threshold` | `None` | 基於詞間隔的段落分割（單位：幀，需為正整數）。當兩個連續詞之間的間隔超過此閾值時，強制分割為新段落；若同時啟用 `segment_separators`，NemoScribe 會保留標點分段並額外套用 gap 分段。 |
| `ab_test.vad` | `true` | 不確定 VAD 是否適合時，先同時產生 VAD / no-VAD 候選字幕。 |

---

## 🤖 LLM 後處理 (LLM Post-processing)

**適用情境：** 字幕中人名、專有名詞辨識有誤，或需要更高的一致性。

ASR 模型在辨識人名和專有名詞時有先天限制（例如將 "Kylie Estevez" 聽成 "Alias of us"）。LLM 後處理透過大型語言模型修正這類錯誤。

### 前置條件

```bash
# 安裝 LLM 相依套件
uv sync --extra llm

# 設定 API 金鑰
cp .env.example .env
# 編輯 .env，加入：OPENAI_API_KEY=sk-... 或 ANTHROPIC_API_KEY=sk-ant-...
```

### 推薦設定

| 提供商 | 模型 | 品質 | 成本/集 | 建議場景 |
|--------|------|------|---------|----------|
| OpenAI | `gpt-5.4-mini` | 強 | $0.75/$4.50 每 input/output MTok | **預設**；低成本，已於 2026-11-13 實際呼叫驗證 |
| Anthropic | `claude-sonnet-5` | 優秀 | 2026-08-31 前 $2/$10 每 input/output MTok；之後 $3/$15 | 選用；provider 與 model 都要指定 |
| OpenAI | `gpt-5.4` | 優秀 | $2.50/$15 每 input/output MTok | 需要更高 OpenAI 品質時 |

### 使用範例

```bash
# 搭配 VAD + LLM（完整推薦流程）
uv run nemoscribe \
    video_path="您的影片.mkv" \
    vad.enabled=true \
    vad.onset=0.2 \
    vad.offset=0.1 \
    vad.min_duration_off=0.05 \
    vad.pad_onset=0.1 \
    vad.pad_offset=0.1 \
    llm_postprocess.enabled=true
```

### 參數說明

| 參數 | 推薦值 | 說明 |
| :--- | :--- | :--- |
| `llm_postprocess.enabled` | `true` | 啟用 LLM 修正 |
| `llm_postprocess.provider` | `openai` | 提供商：`openai` 或 `anthropic` |
| `llm_postprocess.model` | `gpt-5.4-mini` | 模型名稱（更換 provider 時必須一併指定）|
| `llm_postprocess.batch_size` | `20` | 每次送給 LLM 的字幕段落數。增大可提供更多上下文但較慢 |
| `llm_postprocess.max_retries` | `3` | 驗證失敗時的最大重試次數 |

### 已知限制

- **過度修正**：約 10% 的字幕段落可能被不必要地修改（多為輕微變動）
- **語意錯誤**：LLM 難以修正語意層面的錯誤（例如將 "breach" 誤改為 "bridge"）
- **數字漂移**：偶爾會改變數字（例如 "thirty seconds" → "40 seconds"）
- **成本**：需要付費 API；大量處理前請依目前提供商價格與字幕段落數估算

### 運作原理

1. 將字幕分批（每批 20 段）送給 LLM
2. LLM 以 JSON 格式回傳修正結果
3. 驗證修正幅度（相似度檢查，防止過度修改）
4. 若驗證失敗，提供回饋並重試（最多 3 次）
5. 任何環節失敗時，自動降級使用原始字幕

---

## ⚡ 批次處理指令 (Batch Processing)

一次處理整個資料夾的影片（以戲劇/電影模式為例）：

```bash
uv run nemoscribe \
    video_dir="C:\Path\To\Season1" \
    output_dir="C:\Path\To\Subtitles" \
    vad.enabled=true \
    vad.onset=0.2 \
    vad.offset=0.1 \
    vad.min_duration_on=0.1 \
    vad.min_duration_off=0.05 \
    vad.pad_onset=0.1 \
    vad.pad_offset=0.1 \
    vad.filter_speech_first=false \
    audio.max_chunk_duration=60 \
    audio.smart_segmentation=true
```

---

## ❓ 常見問題 FAQ

### Q: 處理一小時的影片大約需要多久？
**A:** 取決於您的 GPU 效能。以 RTX 3080 為例，一小時影片約需 3-5 分鐘處理時間。開啟 VAD 會稍微增加處理時間，但能大幅提升品質。

### Q: GPU 記憶體不足 (CUDA out of memory) 怎麼辦？
**A:** 嘗試縮短切分長度：
```bash
audio.max_chunk_duration=30  # 從 60 秒改為 30 秒
```

### Q: 字幕出現亂碼或奇怪符號？
**A:** 這通常是編碼問題。NemoScribe 輸出的 SRT 檔案為 UTF-8 編碼，請確認您的播放器或編輯器支援 UTF-8。

### Q: 為什麼有些對話還是被漏掉了？
**A:** 嘗試調低 VAD 靈敏度門檻：
```bash
vad.onset=0.15  # 從 0.2 調到 0.15，更加敏感
```
注意：過低（如 0.1 以下）可能會把雜音也辨識進來，且時間戳記準確度會下降。

若調整 VAD 後漏掉的仍是**重複的字詞或 false starts**（例如結巴、連續喊同一個名字），這是 `parakeet-tdt-0.6b-v2` 模型本身的已知限制（相較 1.1b 模型的退化，見[官方討論 #8](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/discussions/8)），無法靠參數修正。需要逐字保留不流暢語時，請改用 `pretrained_name="nvidia/parakeet-tdt-1.1b"`。

### Q: 可以處理非英文的影片嗎？
**A:** `parakeet-tdt-0.6b-v2` 模型專為英文優化。處理其他語言建議使用：
- `nvidia/parakeet-tdt-0.6b-v3`：支援 25 種語言，自動語言偵測
- `nvidia/canary-1b-v2`：支援 25 種語言，並可進行翻譯

使用方式：
```bash
uv run nemoscribe video_path="影片.mp4" pretrained_name="nvidia/parakeet-tdt-0.6b-v3"
```

### Q: 字幕段落太長（超過 30 秒）怎麼辦？
**A:** 這通常發生在快速對話場景，嘗試以下方法：

1. **確認標點分割已啟用**（預設開啟）：
   ```bash
   decoding.segment_separators=".,?,!"
   ```

2. **降低 VAD 的 min_duration_off** 來保留更多對話間隙：
   ```bash
   vad.min_duration_off=0.05  # 預設 0.2
   ```

3. **使用 `segment_gap_threshold` 基於詞間隔分割**：
   ```bash
   decoding.segment_gap_threshold=20  # 當詞間隔超過 20 幀時分割
   ```

4. 若只想依 gap 分段、不想保留標點切段，可額外停用：
   ```bash
   decoding.segment_separators=
   ```

5. 如果仍有超長段落，這可能是連續快速對話沒有靜音間隙的正常現象。

### Q: 如何確認 CUDA/GPU 是否正常運作？
**A:** 執行以下指令檢查：
```bash
uv run python scripts/check_cuda.py
```
