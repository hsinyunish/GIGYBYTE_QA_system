# GIGABYTE AORUS MASTER 16 AM6H RAG QA System

這是一個專為 4GB VRAM 有限資源（例如消費級筆電或 Colab 限制）設計的**純 Python RAG 問答系統**，專門提供 GIGABYTE AORUS MASTER 16 AM6H 旗艦筆電產品規格的精準檢索與問答。

本系統遵照招募實作測驗要求，**不依賴 LangChain、LlamaIndex 等大型框架**。從 Chunking、TF-IDF 向量索引建置、中文單字元（Unigram）與英文單字混合 Tokenizer 實作、向量檢索、Prompt 組裝，到最後的 Streaming 串流推論，皆使用 Python 標準庫與 NumPy 完成。推論引擎採用 `llama-cpp-python`，支援 Mac Metal 與 GPU 加速。

---

## 🚀 快速開始 (Quick Start)

### 1. 環境管理與相依套件安裝 (`uv`)

本專案使用 `uv` 進行快速、可靠的虛擬環境及套件管理：

```bash
# 1. 建立 Python 3.11 虛擬環境
uv venv --python 3.11 --cache-dir .uv_cache

# 2. 啟用虛擬環境
source .venv/bin/activate

# 3. 安裝專案相依套件（以編輯模式安裝，自動編譯 llama-cpp-python）
uv pip install --cache-dir .uv_cache -e .
```

> [!NOTE]
> * **macOS / Apple Silicon**: 安裝時 `llama-cpp-python` 會自動啟用 Metal GPU 加速編譯。
> * **NVIDIA GPU (Linux/Windows)**: 若要啟用 CUDA 加速，請指定額外索引網址安裝預編譯版本：
>   ```bash
>   uv pip install --force-reinstall --no-cache-dir llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
>   ```

### 2. 下載 SLM 模型 (量化 GGUF)

執行 Python 下載指令，會自動下載極佳推理能力且適配 4GB VRAM 的模型，並將快取引導至本機工作區避免權限衝突：

```bash
uv run python scripts/download_model.py
```
* 預設下載：`Qwen/Qwen2.5-3B-Instruct-GGUF` 中的 `qwen2.5-3b-instruct-q4_k_m.gguf`（大小約 2.02 GB）。

### 3. 建立向量索引

將 `data/specs.json` 中的結構化規格表與 `data/knowledge.txt` 文字敘述，轉換為高精度 TF-IDF 向量索引：

```bash
uv run python scripts/build_index.py
```
* 生成輸出：`data/index.npz` (矩陣與詞彙表) 與 `data/chunks.json` (切分後的文本段落)。

### 4. 啟動 RAG 問答

* **互動模式（載入模型一次，後續回答即時流暢）**：
  ```bash
  uv run python rag.py --model models/qwen2.5-3b-instruct-q4_k_m.gguf
  ```
* **單次一shot查詢**：
  ```bash
  uv run python rag.py --model models/qwen2.5-3b-instruct-q4_k_m.gguf --query "AORUS MASTER 16 AM6H-BYH 的 GPU 是什麼？"
  ```

### 5. 系統效能評測

對系統進行 TTFT (首字延遲)、TPS (每秒生成字數) 及檢索速度的定量分析：

```bash
uv run python bench.py --model models/qwen2.5-3b-instruct-q4_k_m.gguf
```

---

## 💡 模型選擇與 4GB 資源限制考量

> [!TIP]
> 系統最終選用：**`Qwen2.5-3B-Instruct-GGUF` (`Q4_K_M` 量化版本)**

* **VRAM 佔用與 4GB 限制符合度**：
  * `Qwen2.5-3B-Instruct` 4-bit 量化模型檔案僅約 **2.02 GB**。
  * 載入至 `llama.cpp` 時，設定 `n_gpu_layers=-1`（全部圖層載入 GPU），執行時 VRAM 佔用約為 **2.5 ~ 2.8 GB**，在 4GB VRAM 消費級顯示卡上運行仍留有充足裕度。
* **推理與語言能力**：
  * 較諸 1.5B 級別，3B 模型擁有顯著更強的「多規格對比」、「語意邏輯遵循」與「中英混合語境理解」實力。
  * 對於「比較 BZH、BYH、BXH 三者差異」等邏輯指令，3B 能夠非常精準且不產生幻覺地從 Context 中擷取資訊。

---

## 🛠️ RAG 架構設計與特色

1. **結構化資料高精度整合**
   傳統 RAG 在讀取表格時容易混淆，本系統在 [build_index.py](scripts/build_index.py) 中專門設計了 `specs.json` 解析器，將每個規格型號（BZH, BYH, BXH）的顯示卡 (GPU)、記憶體 (VRAM)、最大功耗 (Max TGP)、AI Boost 頻率合併整合為一個**完整規格區塊**。
   * 這使得像「請比較不同型號差異」這類問題，只需精準檢索出該 3 個型號的 consolidated chunks，即可攜帶所有必要規格細節，避免資訊碎片化遺失。
2. **無框架混合 Tokenizer**
   針對中英文混合提問，本專案手寫設計了 `Unigram (Chinese) + Alphanumeric (English)` 的 Tokenizer。中文漢字以「單字」切分，英文以「單字/數字」切分，並自動過濾常見的中英文 Stop Words（如 `the`, `of`, `的`, `和`）。
   * 解決了傳統 space-split 或是拼音 tokenizer 在無 Jieba 分詞時對中文 TF-IDF 匹配率極低的問題，實現了精確的 Cosine Similarity 檢索。
3. **幻覺防護限制**
   Prompt 中加入嚴格防護，限制模型僅能使用 Context 所提之規格事實回答。如答案不存在，回答「在提供的規格說明中找不到答案」，有效遏止 SLM 常見的過度外推與幻想。

---

## 📊 性能評測結果 (Performance Benchmarks)

測試環境：Apple Silicon M-series 晶片本機（模擬 4GB 顯示卡受限環境，透過 Metal 全層數加速）。

### 1. 定量指標 (Quantitative Summary)

| No. | 評測問題 (Benchmark Query) | 檢索耗時 (Retrieval) | 首字延遲 (TTFT) | 生成速度 (TPS) | 總生成耗時 (Total Gen) |
|---|---|---|---|---|---|
| 1 | What are the CPU and display specifications of the laptop? | 0.0030 s | 2.5109 s | 19.57 tokens/s | 15.5906 s |
| 2 | AORUS MASTER 16 AM6H-BYH 的 GPU 和 VRAM 是什麼？ | 0.0033 s | 3.2565 s | 20.80 tokens/s | 15.5619 s |
| 3 | 請比較 BZH、BYH、BXH 的 GPU、VRAM 和 TGP 差異 | 0.0018 s | 2.2828 s | 20.94 tokens/s | 14.5078 s |
| 4 | What is the battery and adapter specification? | 0.0016 s | 1.2374 s | 21.28 tokens/s | 13.2685 s |

* **極速檢索**：受惠於自建輕量化 TF-IDF，檢索延遲低至 **2~5 毫秒**，對比 Embedding 模型節省了巨大記憶體與算力開銷。
* **低延遲首字**：TTFT 在 1.2s ~ 3.2s 之間（包含 Prompt Evaluation 速度），流暢體驗優異。
* **流暢輸出**：TPS 穩定在 **20 ~ 21 tokens/sec**，在大語言模型中屬於非常流暢、舒適的閱讀輸出速度。

### 2. 定性分析與生成範例 (Qualitative & Generation Samples)

* **對比提問範例**：
  > **Query**: `請比較 BZH、BYH、BXH 的 GPU、VRAM 和 TGP 差異`
  > **Response**:
  > BYH、BZH、BXH 的 GPU、VRAM 和 TGP 差異如下：
  > - **GPU**:
  >   - BYH 使用 NVIDIA GeForce RTX 5080 Laptop GPU
  >   - BZH 使用 NVIDIA GeForce RTX 5090 Laptop GPU
  >   - BXH 使用 NVIDIA GeForce RTX 5070 Ti Laptop GPU
  > - **VRAM**:
  >   - BYH 具備 16GB GDDR7
  >   - BZH 具備 24GB GDDR7
  >   - BXH 具備 12GB GDDR7
  > - **TGP**:
  >   - BYH 最大功耗為 175W with Dynamic Boost
  >   - BZH 最大功耗為 175W with Dynamic Boost
  >   - BXH 最大功耗為 140W with Dynamic Boost
  * **結果評價**：完全基於 `specs.json` 中結構化資料動態生成的 Consolidated Chunks，準確對比了三款最新 RTX 50 系列顯示卡規格，無任何錯漏與幻覺。
