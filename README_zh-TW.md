# 🌙 Tsukuyomi Chat (月讀醬) — 兼具個性、記憶與知識的本地 AI 夥伴

[English](README.md) | **繁體中文**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.143%2B-009688?logo=fastapi&logoColor=white)
![Apple Silicon MLX](https://img.shields.io/badge/Apple_Silicon-MLX_Metal-black?logo=apple&logoColor=white)
![Live2D](https://img.shields.io/badge/Live2D-Cubism_4-ff69b4)

一款採用 **Zero-LangChain 原生架構**打造的互動式情感桌面夥伴與本地 AI 研究助理。**月讀醬 (Tsukuyomi-chan)** 將 **Live2D 動態立繪**、**可即時中斷的串流輸出與思考過程折疊 (CoT)**、**Thinking Level 推理模式切換**、**四階段結構化長期記憶系統**、**Apple Silicon 原生 MLX GPU 加速（另提供實驗性 Windows/Linux CUDA 支援）**，以及**本地／聯網混合檢索 RAG 引擎**，無縫整合至統一的深色毛玻璃網頁介面中。

<p align="center">
  <img src="docs/screenshots/chat-live2d.png" alt="Tsukuyomi Chat 主介面" width="92%">
</p>

---

## 📸 介面預覽

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/chat-live2d.png" alt="互動對話與 Live2D" width="100%">
      <br>
      <sub><b>💬 互動對話與 Live2D 立繪</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/memory-inspector.png" alt="長期記憶筆記管理" width="100%">
      <br>
      <sub><b>🧠 長期記憶筆記管理 (Memory Inspector)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshots/local-rag.png" alt="本地混合檢索 RAG 面板" width="100%">
      <br>
      <sub><b>📎 本地檔案混合檢索 RAG</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshots/research-studio.png" alt="自主研究工作室" width="100%">
      <br>
      <sub><b>🌐 自主研究工作室 (Research Studio)</b></sub>
    </td>
  </tr>
</table>

---

## ✨ 核心特色

* **💬 生動的女僕人設與動態親密度系統**：
  * 以自然流暢的繁體中文對話，並透過即時情緒標籤（`[emotion:tag]`）連動 Live2D 表情與動作。
  * 內建動態親密度階段（`冷淡期` → `普通期` → `親密期` → `羈絆期`），採指數平滑演算法並持久化儲存於 SQLite。
* **🚀 跨平台雙推論引擎 (`mlx_engine.py`)**：
  * **macOS (Apple Silicon)**：原生 **MLX (`mlx-lm` / `mlx-vlm`)** 加速，透過專屬單執行緒 Metal GPU Worker (`ThreadPoolExecutor(max_workers=1)`) 與明確的 Stream 綁定，徹底消除跨執行緒 Metal 崩潰問題。
  * **Windows / Linux (NVIDIA CUDA)（實驗性）**：自動降級至 **PyTorch `transformers`** + **`bitsandbytes` (4-bit NF4 / 8-bit)** 量化與 `TextIteratorStreamer`，並自動將 `mlx-community/*` 模型 ID 對應至標準 HuggingFace 倉庫。
  * **無洩漏熱切換模型**：可直接在網頁介面切換模型（如 *Gemma 3 4B*、*Gemma 4 E4B*、*Gemma 3 12B*），自動卸載舊權重並釋放 VRAM／統一記憶體快取。
* **🧠 Thinking Level 推理模式切換與推理統計面板**：
  * 支援三段式推理控制：**Instant**（快速回覆、關閉思考）、**Auto**（依問題複雜度、附圖、RAG 或聯網自動啟用思考）與 **Deep Thinking**（強制開啟深度推理）。
  * 每則回覆皆可展開 **Inference Statistics** 浮動面板，即時檢視目前模型、首字延遲 (**TTFT**)、生成速度 (**tokens/s**)、思考與回覆 Token 數及總耗時；並支援一鍵**複製**與**重新生成**。
* **🗂️ 四階段結構化長期記憶系統 (`memory_manager.py`)**：
  * **Storage（雙軌儲存）**：結合結構化 SQLite 資料表（`memory_items`，支援 `core` / `preference` / `episodic` 分類、重要度、時間戳記與存取次數）與 ChromaDB 語意向量索引（複用共享 `BGE-Small` 嵌入模型），並支援舊版資料表自動無痛遷移。
  * **Retrieval（雙路召回）**：將常駐的**核心使用者畫像 (Core Profile)** 與 **BGE + BM25 混合檢索**結合，依據語意相關度、時間衰減與重要度進行複合排序。
  * **Update（衝突消解狀態機）**：由背景常駐 1B 輔助模型 (`gemma-3-1b-it-4bit`) 搭配前置問句過濾與候選驗證，執行 `ADD` / `UPDATE` / `DELETE` / `NOOP` 狀態機與低活躍記憶智慧淘汰。
  * **Generation & 管理介面**：將分層記憶連同相對時間標記注入系統提示詞，並提供 **記憶筆記管理視窗** (`/api/memory`) 隨時檢視、新增、編輯或刪除單筆記憶。
* **⚡ 即時 NDJSON 串流與真正中斷生成**：
  * 透過 `/chat/stream` 逐字串流輸出，即時分離可折疊的深度思考區塊（`月讀醬的深度思考過程`）與乾淨的對話本文。
  * **即時中斷機制**：生成途中點擊停止按鈕，前端以 `AbortController` 斷開並觸發後端 `threading.Event`，立即中止 GPU 推論、跳過 TTS 合成並保留已輸出內容。
* **📎 程式碼與學術論文混合本地 RAG (`local_file_rag.py`)**：
  * **精準行號與頁碼引用**：切分 C/C++/Python 原始碼並保留精確行號區間（`Lines X-Y`），解析 PDF 論文並標註頁碼（`Page P`）。
  * **混合檢索與單檔開關**：整合 **BM25**（支援 C++ `snake_case`、英文與結巴中文斷詞）與 **BGE-Small (`BAAI/bge-small-zh-v1.5`)** 稠密向量檢索，並可在右側面板逐一勾選或全選啟用檔案。
* **🌐 三層聯網搜尋引擎與自主研究工作室**：
  * 內建 **Tavily API（優先）→ 自架 SearXNG → DDGS（免費免 Key 備援）** 三層降級架構，搭配正則淨化與 1B 代名詞指代消解，並自動略過個人記憶回想類提問。
  * 專屬 **Research 模式**支援自動規劃大綱、網路檢索、即時進度追蹤，以及 Markdown / JSON / TXT 報告匯出。
* **🎨 深色毛玻璃 UI 與日文語音合成 (VOICEVOX)**：
  * 自訂深紫粉毛玻璃對話框取代瀏覽器原生 `prompt()` / `confirm()`，並針對繁體中文輸入法（IME）最佳化 Enter 送出判定。
  * 由 1B 輔助模型將月讀醬的回覆翻譯為可愛日文女僕語氣，透過本機 **VOICEVOX**（*猫使ビィ / Catshibi*）即時合成語音播放。

---

## 🏗️ 系統架構

```mermaid
graph TD
    User([使用者 / 瀏覽器]) <-->|HTTP / NDJSON 串流 + 中斷訊號| API[FastAPI 後端 - app.py]

    subgraph "前端介面層 (毛玻璃 UI)"
        UI[對話與研究介面] <--> Live2D[Live2D Cubism 4 - Hiyori]
        UI -->|即時 CoT 解析| CoT[可折疊思考區塊 & 推理統計]
        UI -->|單檔開關與上傳| LocalDrop[本地 RAG 面板]
        UI -->|記憶增刪改查| MemUI[記憶筆記管理視窗]
        UI -->|模型熱切換與參數| Settings[動態設定 & Thinking Level]
    end

    subgraph "跨平台雙 LLM 推論引擎 (mlx_engine.py)"
        API <--> Worker[專屬 GPU Worker 執行緒]
        Worker --> MainLLM[主模型: Gemma 3 4B / Gemma 4 E4B / 12B]
        Worker --> AuxLLM[輔助 1B 模型: Gemma 3 1B 4-bit]
        MainLLM <--> Hardware[(macOS MLX Metal / Linux & Win CUDA)]
        AuxLLM <--> Hardware
    end

    subgraph "四階段記憶與語音管線"
        API <--> MemSys[MemorySystemManager - memory_manager.py]
        MemSys <--> AuxLLM
        MemSys <--> SQLite[(SQLite: memory_items, 親密度與設定)]
        MemSys <--> MemVec[(ChromaDB: user_memory_vectors)]
        AuxLLM -->|快速日文翻譯| TTS[VOICEVOX 引擎 :50021]
        TTS -->|WAV 語音| UI
    end

    subgraph "混合 RAG 與聯網搜尋引擎"
        API <--> LocalRAG[本地混合 RAG - local_file_rag.py]
        LocalRAG --> Chroma[(ChromaDB - BGE-Small-zh-v1.5)]
        LocalRAG --> BM25[(BM25 - 程式碼 / LaTeX / Jieba)]
        API <--> WebSearch[三層聯網搜尋: Tavily / SearXNG / DDGS]
        API <--> Research[自主研究工作室 - service.py]
    end
```

---

## 📋 環境需求

* **作業系統**：
  * **macOS**：Apple Silicon (M1 / M2 / M3 / M4)，支援原生 MLX Metal GPU 加速。
  * **Windows / Linux**：支援 CUDA 12.x 之 NVIDIA GPU（或 CPU 降級執行）。
* **Python**：`3.10` 以上版本（建議使用 `uv` 或 `venv` 管理虛擬環境）。
* **VOICEVOX 引擎**（選配，用於日文語音合成播放）。
* **Tavily API Key**（選配，用於高穩定度即時聯網搜尋與自主研究；未填寫時會自動啟用免費備援搜尋）。

---

## 🚀 安裝與設定

### 1. 下載專案

```bash
git clone https://github.com/Gabriel0w0/tsukuyomi-chat.git
cd tsukuyomi-chat
```

### 2. 安裝相依套件

#### 方案 A：macOS (Apple Silicon — MLX) *（推薦）*

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

#### 方案 B：Windows / Linux (NVIDIA CUDA — PyTorch + BitsAndBytes) *（實驗性）*

```bash
python -m venv .venv
# Linux / macOS 啟用：source .venv/bin/activate
# Windows (PowerShell) 啟用：.\.venv\Scripts\Activate.ps1

# 1. 先升級 pip 與核心建置工具
python -m pip install --upgrade pip setuptools wheel

# 2. 安裝 requirements.txt 相依套件
python -m pip install -r requirements.txt

# 3. 強制安裝支援 NVIDIA CUDA 的 PyTorch（避免被 CPU 版本覆蓋）
python -m pip uninstall -y torch torchvision torchaudio
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126 --no-deps

# 4. 驗證 GPU 偵測（應印出：True | NVIDIA GeForce ...）
python -c "import torch; print(torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')"
```

### 3. 啟動 VOICEVOX 引擎（選配，用於語音合成）

透過 Docker 在本機啟動 VOICEVOX 引擎（或直接開啟桌面版 VOICEVOX 應用程式）：

```bash
# CPU / macOS / Windows / Linux：
docker run -d --name voicevox_engine -p 50021:50021 voicevox/voicevox_engine:latest

# NVIDIA GPU (Linux / Windows)：
docker run -d --gpus all --name voicevox_engine -p 50021:50021 voicevox/voicevox_engine:nvidia-latest
```

### 4. 參數設定 (`config.py`)

可先檢視 `config.py` 中的預設參數（啟動後亦可直接在網頁設定介面即時調整）：

| 參數名稱 | 預設值 | 說明 |
| --- | --- | --- |
| `CHAT_MODEL` | `"mlx-community/gemma-3-4b-it-8bit"` | 日常對話預設模型（CUDA 環境會自動對應 HF 模型） |
| `RESEARCH_MODEL` | `"mlx-community/gemma-3-12b-it-4bit"` | 深度研究報告撰寫用模型 |
| `MEMORY_MODEL_ID` | `"mlx-community/gemma-3-1b-it-4bit"` | 輕量 1B 模型，負責記憶 JSON 萃取與日文翻譯 |
| `MAX_TOKENS` | `8192` | 最大生成與上下文視窗 Token 數 |
| `MAX_MEMORY` | `10` | 送入 LLM 的短期對話歷史輪數 |
| `MAX_FACTS_PER_USER` | `20` | SQLite 中每位使用者的長期記憶上限條數 |

---

## ▶️ 啟動與使用

使用 `uvicorn` 啟動 FastAPI 伺服器：

```bash
uvicorn app:app --host 127.0.0.1 --port 5000 --reload
```

開啟瀏覽器前往：
👉 **`http://127.0.0.1:5000`**

### 主要使用流程

1. **互動對話、推理模式切換與即時中斷 (`Chat`)**：
   * 與月讀醬即時串流對話；生成途中隨時點擊**停止 (⏹)** 按鈕可立即中止推論並保留已輸出內容。
   * 點擊輸入框內的 **Thinking Level** 按鈕，自由切換 `Instant`、`Auto` 或 `Deep Thinking` 模式。
   * 點擊**模型標籤**可即時熱切換 *Gemma 3 (4B)*、*Gemma 4 (E4B)* 或任意自訂 HuggingFace／本機模型。
   * 點擊**地球 (🌐)** 按鈕開啟即時聯網搜尋，同時保留個人長期記憶畫像。
2. **長期記憶筆記管理 (`互動與記憶 → 記憶筆記管理`)**：
   * 隨時檢視月讀醬記住的所有關於你的事實，並支援手動新增、編輯或刪除單筆記憶。
3. **程式碼與論文混合 RAG (`+` 快捷選單與右側面板)**：
   * 上傳單一 `.pdf`、`.cpp`、`.h`、`.py`、`.tex`、`.md` 檔案或整個專案資料夾。
   * 在右側 **Local RAG** 面板勾選欲啟用的檔案，月讀醬僅會針對勾選檔案進行檢索並精準標註**行號 (`Lines X-Y`)** 或**頁碼 (`Page P`)**。
4. **自主研究工作室 (`Research`)**：
   * 輸入研究主題即可自動規劃大綱、蒐集網路資料並彙整結構化報告，支援 Markdown / JSON / TXT 匯出。
5. **個人化設定 (`⚙️ Settings`)**：
   * 即時調整主題、字體大小、Tavily API Key、`CHAT_MODEL`、`RESEARCH_MODEL`、`MEMORY_MODEL_ID`、`MAX_TOKENS`、`MAX_MEMORY` 與 `MAX_FACTS_PER_USER`。

---

## 🎭 情緒標籤協議 (Emotion Tag Protocol)

月讀醬會在每則回覆開頭加上情緒標籤（前端會自動隱藏，並用來驅動 Live2D 表情與計算親密度權重）：

| 情緒標籤 | Live2D 表情 | 親密度權重 | 行為與語氣說明 |
| --- | --- | --- | --- |
| `[emotion:joy]` | 開心 / 微笑 | `+1` | 正向回饋、興奮、溫暖鼓勵 |
| `[emotion:cute]` | 眨眼 / 俏皮 | `+1` | 甜美、撒嬌或俏皮的女僕互動 |
| `[emotion:shy]` | 臉紅 / 害羞 | `+2` | 害羞、被誇獎或深厚情感流露 |
| `[emotion:neutral]` | 平靜 / 專注 | `0` | 理性分析、技術解答或沉穩說明 |
| `[emotion:sad]` | 淚眼 / 難過 | `-1` | 同理安慰、擔心或感到抱歉 |
| `[emotion:angry]` | 鼓臉 / 生氣 | `-2` | 傲嬌式小生氣或不滿 |

---

## ⚖️ 授權與致謝

1. **VOICEVOX**：語音合成由 **VOICEVOX** 搭配 **猫使ビィ (Catshibi)** 音源提供，使用須遵守 [VOICEVOX 使用條款](https://voicevox.hiroshiba.jp/term/)。
2. **Live2D 模型**：範例模型 **「桃瀬日和 (Hiyori Momose)」** 著作權歸 Live2D Inc. 所有，本專案僅依 [Live2D 免費素材授權條款](https://www.live2d.com/eula/live2d-sample-model-terms_en.html) 用於**非商業、個人學習與學術研究用途**。
3. **開源生態系**：感謝 [MLX](https://github.com/ml-explore/mlx)、[HuggingFace Transformers](https://github.com/huggingface/transformers)、[Sentence-Transformers](https://www.sbert.net/)、[ChromaDB](https://www.trychroma.com/)、[FastAPI](https://fastapi.tiangolo.com/) 與 [Tavily](https://tavily.com/) 等開源專案與工具。

---

> **免責聲明**：本專案僅供學術研究與個人學習使用，嚴禁任何形式的商業散佈或未經授權使用第三方素材。