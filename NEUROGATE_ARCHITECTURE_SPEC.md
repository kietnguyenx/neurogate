# NeuroGate — Architecture Specification & Context Handoff

> **Context Handoff từ cuộc hội thoại:** *Machine Learning Engineer Project Ideas* (`3d3f3671-7730-4a3e-91e3-2226363b6bf7`)  
> **Mục tiêu:** Đóng gói toàn bộ quyết định thiết kế, bài toán thực tế, kiến trúc 6 trạm, bộ dataset, tiêu chí Pass/Fail và lộ trình triển khai **NeuroGate** để tiếp tục làm việc trực tiếp trong workspace `EdgeLogic-AOI` (hoặc tách sang repo mới `D:\Download\Workspace\Project\NeuroGate`, giữ nhánh cũ `archive/aoi-v1`).

---

## 1. Bối cảnh & Định vị Sản phẩm

- **Tên dự án / tiêu đề CV:** **`NeuroGate — ML-Routed, Token-Optimized & Speculative AI Gateway`**
- **Tagline:** *A self-hosted, OpenAI/Anthropic-compatible AI Gateway & MCP Context Optimizer combining ML cost routing, prompt/output token compression, dual-surface guardrails, and speculative local inference.*
- **Mục đích kép:**
  1. **Tự sử dụng hằng ngày (Dogfooding):** Chạy nền ở `http://localhost:8000` để tối ưu chi phí/quota API, né lỗi `429`/lag và tự tận dụng GPU local (RTX 4050 6GB) cho công việc hằng ngày (cắm vào **`SecureDoc-AI`**, **`QueryLens`**, **Codex CLI**, **Claude Code**, **Open WebUI**, **Cline/Cursor/Aider**, và **Antigravity** qua MCP).
  2. **Mảnh ghép #4 trên CV AI / ML Engineer Intern:** Nối liền hệ sinh thái với `SecureDoc-AI` (Hybrid RAG), `QueryLens` (Text-to-SQL Agent) và Đồ án `traffic-context-representation` (`YOLO26-L` + `SegFormer-B3`), đồng thời áp dụng trọn vẹn cả 2 chứng chỉ **Machine Learning Specialization (Stanford / DeepLearning.AI)** và **Generative AI with LLMs (DeepLearning.AI & AWS)**.

---

## 2. Những gì Tái sử dụng vs. Thay thế từ `EdgeLogic-AOI`

> **Lưu ý Git an toàn:** Trước khi chỉnh sửa bất kỳ file nào trong `EdgeLogic-AOI`, nên lưu nguyên hiện trạng vào nhánh/tag `archive/aoi-v1` (hoặc tạo thư mục độc lập `D:\Download\Workspace\Project\NeuroGate` rồi copy các module lõi sang).

| Thành phần trong `EdgeLogic-AOI` | Chuyển đổi sang `NeuroGate` |
| :--- | :--- |
| **Split-Conformal 3-Way Triage** *(Finite-Sample Risk Control)* | **Giữ nguyên lõi toán học** → áp dụng cho **ML Router & Dual-Surface Guardrail** (`ALLOW / LOCAL` · `UNCERTAIN -> ESCALATE TO CLOUD/JUDGE` · `BLOCK`), đảm bảo giới hạn rủi ro $\alpha \le 0.05$. |
| **Intel NNCF / ONNX INT8 Quantization** | **Giữ nguyên tư duy tối ưu CPU** → nén các encoder nhỏ (`mDeBERTa-v3` / `XLM-RoBERTa`) sang **ONNX INT8** để toàn bộ Control Plane chạy **`p95 < 30 ms` trên CPU** (0 MB VRAM). |
| **FastAPI + WebSocket + Workbench UI** | Chuyển thành **OpenAI/Anthropic-Compatible Proxy Server** + **Control Plane Dashboard & Live Playground** (có thanh trượt `Cost ↔ Quality`, biểu đồ tiền tiết kiệm, Split-Screen tốc độ Local vs Speculative). |
| **MLflow + PyTest + GitHub Actions CI + Docker** | **Giữ nguyên toàn bộ chuẩn engineering**. |
| `MVTec` ốc vít, `PatchCore/EfficientAD`, `cpp_edge_engine/` | **Loại bỏ** khỏi phiên bản `NeuroGate` (lưu ở nhánh `archive/aoi-v1`). |

---

## 3. 6 Bài toán Thực tế mà Dev AI Đang Nan giải & Kiến trúc 6 Trạm Hợp nhất

Toàn bộ 6 bài toán thực tế đều hội tụ trên **1 đường ống xử lý thống nhất**:

```text
Clients: [SecureDoc-AI] [QueryLens] [Codex CLI] [Claude Code] [Open WebUI / Cline / Aider]
                                        │
                                        ▼  (1 dòng base_url: /v1/chat/completions hoặc /v1/messages)
╔══════════════════════════════════════════════════════════════════════════════════════════╗
║  TẦNG 1 — CONTROL PLANE (Chạy CPU / ONNX INT8, SLA tổng p95 < 30 ms)                     ║
║                                                                                          ║
║  [Trạm 1] Dual-Surface Guardrail (ONNX INT8 <15ms) + Anomaly/OOD Detector                ║
║           • Quét CẢ User Prompt (Direct) LẪN Retrieved RAG/PDF/Tool Context (Indirect)   ║
║           • Phát hiện Prompt Injection / Jailbreak / PII / Out-of-Distribution prompts     ║
║                                                                                          ║
║  [Trạm 2] CacheAligner + Semantic Cache + Token Waste Auditor (<5ms, 0-token)            ║
║           • Đẩy metadata động (timestamp, session_id, user_id) xuống cuối prompt         ║
║             để giữ Prefix tĩnh 100% -> ăn giảm giá Provider KV Prefix Cache (50-90%)     ║
║           • Semantic Cache trả ngay câu lặp/tương đương (<10ms, $0)                      ║
║                                                                                          ║
║  [Trạm 3] Context & Output Optimizer (<20ms)                                             ║
║           • SmartCrusher (0-token, <2ms): nén JSON/SQL/tool output lặp, bỏ null/thừa     ║
║           • Dynamic Tool Pruning (BM25): khi len(tools) > 5, chỉ giữ Top-K tools liên quan║
║           • ML Prompt Compressor (LLMLingua-2 ONNX INT8): bật khi prompt > 500 tokens,   ║
║             khóa Protected Tokens (số tiền, SQL identifiers, mã luật, từ phủ định)       ║
║           • Adaptive Output Policy (kiểu Ponytail: lite / balanced / strict / off):      ║
║             cắt 30-50% Output tokens (đắt gấp 3-4x Input) mà vẫn giữ type/error safety   ║
║                                                                                          ║
║  [Trạm 4] Cost-Aware ML Router + Conformal 3-Way + Bandit (Thompson Sampling)            ║
║           • Học P(Weak/Local wins or ties Strong | prompt x) — so sánh:                  ║
║             Logistic Regression (baseline) -> LightGBM -> mDeBERTa/XLM-R ONNX INT8       ║
║           • Probability Calibration + Split-Conformal 3-Way Triage (Easy/Uncertain/Hard) ║
║           • Multi-Armed Bandit (Thompson Sampling) + Circuit Breaker: tự đo p95 latency  ║
║             & error rate thời gian thực để né provider đang dính 429 hoặc lag 100s+      ║
╚═══════════════════════════════╤════════════════════════════════════╤═════════════════════╝
                                │ Câu KHÓ / UNCERTAIN (~25-30%)      │ Câu DỄ (~70-75%)
                                ▼                                    ▼
                     [ Cloud Frontier LLM ]          ╔═════════════════════════════════════╗
                     (Gemini / OpenRouter)           ║ TẦNG 2 — LOCAL EXECUTION ($0)       ║
                                                     ║ [Trạm 5] SpecServe Engine           ║
                                                     ║ • llama.cpp / vLLM backend          ║
                                                     ║ • Speculative Decoding (chung họ):  ║
                                                     ║   Qwen3-0.6B draft -> Qwen3-4B/8B   ║
                                                     ║ • Prefix KV-Cache + GGUF/AWQ 4-bit  ║
                                                     ║ • Grammar-Constrained JSON (100%)   ║
                                                     ╚═════════════════════════════════════╝
                                │                                    │
                                └───────────────┬────────────────────┘
                                                ▼
                     [Trạm 6] Async Shadow Traffic Evaluator (Chạy nền 5-10% traffic)
                     • Nhân bản ngầm sang model ứng viên, đo JSON validity & semantic drift
                       chống Silent Regression trước khi rollout model/prompt mới
```

---

## 4. Hợp đồng 3 Cổng Giao tiếp (Universal Compatibility)

1. **`POST /v1/chat/completions` & `GET /v1/models` (Chuẩn OpenAI + SSE Streaming + `tools` + `response_format`):**
   - Cắm trực tiếp bằng 1 dòng `OPENAI_BASE_URL=http://localhost:8000/v1` vào: **`SecureDoc-AI`**, **`QueryLens`**, **Codex CLI**, **Open WebUI**, **Cline / Roo Code**, **Continue.dev**, **Aider**, **Cursor**, **Dify**, **n8n**, **LangGraph**.
2. **`POST /v1/messages` (Anthropic Messages Adapter nhẹ):**
   - Cắm trực tiếp vào **Claude Code** qua `ANTHROPIC_BASE_URL=http://localhost:8000` (khi dùng chế độ API key / custom provider).
3. **Standalone `MCP Server` (`python -m src.mcp_server` — FastMCP):**
   - Cắm chính thống vào **Antigravity**, **ChatGPT Web**, **Claude Desktop** để cung cấp các tool:
     - `compress_context(text_or_json, mode, protected_terms)`: Nén log/JSON/tài liệu dài trước khi nạp vào khung chat (tránh Context Rot).
     - `scan_prompt_security(user_prompt, external_context)`: Quét Direct & Indirect Prompt Injection + PII.
     - `estimate_route_and_cost(prompt)`: Dự đoán độ khó, model khuyến nghị và chi phí ước tính.
     - `run_local_fast_task(prompt, json_schema)`: Ủy thác tác vụ phụ sang nhánh Local Speculative (`$0`).

---

## 5. Khớp Kiến thức 2 Chứng chỉ + Tập Dữ liệu Huấn luyện (Chống Data Leakage)

### Ánh xạ 2 chứng chỉ Coursera:
- **Machine Learning Specialization (Andrew Ng):**
  - *Course 1 & 2 (Supervised ML):* TF-IDF + Logistic Regression (baseline) → **LightGBM** → Neural Encoder; Imbalanced Classification; Probability Calibration (Temperature/Platt Scaling); Bias-Variance & Error Analysis.
  - *Course 3 (Unsupervised & RL):* **Isolation Forest / Cosine OOD** (Anomaly Detection); **Multi-Armed Bandit (Thompson Sampling)** cho Adaptive Provider Latency/429 Routing.
- **Generative AI with LLMs (DeepLearning.AI & AWS):**
  - Fine-tuning Encoder (`mDeBERTa-v3` / `XLM-RoBERTa`), Token Classification (`LLMLingua-2`), Quantization (**ONNX INT8**, **GGUF/AWQ 4-bit**), **KV Prefix Caching**, **Speculative Decoding** (Draft-Verify Rejection Sampling), **Grammar-Constrained Decoding**.

### Bộ dữ liệu công khai chuẩn & Quy tắc chống Data Leakage:
| Thành phần ML/DL | Tập dữ liệu chuẩn | Ghi chú chống Data Leakage |
| :--- | :--- | :--- |
| **ML Cost-Aware Router** | `lmsys/chatbot_arena_conversations` + `MT-Bench` / `GSM8K` + tập song ngữ Anh–Việt | Tách tập train/val/test trước khi trích embedding/feature; **tuyệt đối KHÔNG đưa 40 câu `QueryLens` & 50 câu `SecureDoc-AI` vào tập train** (giữ làm held-out integration eval). |
| **Dual-Surface Guardrail** | `deepset/prompt-injections` + `JailbreakBench` + mẫu Indirect PDF/RAG Injection tiếng Việt | Deduplicate theo cosine similarity (`>= 0.90`) giữa train và test. |
| **ML Prompt Compressor** | `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` (hoặc fine-tune/export ONNX INT8 từ encoder đa ngôn ngữ) | Đánh giá chất lượng nén bằng độ chính xác đầu ra thật (end-to-end accuracy retention), không chỉ đo tỷ lệ nén. |
| **Speculative Decoding** | Benchmark trên tác vụ Code/SQL (`QueryLens`), Legal JSON (`SecureDoc-AI`), và `MT-Bench` | Bắt buộc dùng **cùng họ model & chung tokenizer** (`Qwen3-0.6B` draft → `Qwen3-4B` trên RTX 4050 6GB hoặc `Qwen3-8B` trên Colab Pro L4/A100). |

---

## 6. 5 Rủi ro Thực tế & 5 Tiêu chí Thành công (Pass / Fail Gates)

### 5 Rủi ro cần kiểm soát ngay từ thiết kế:
1. **Nén làm tụt Accuracy:** Khắc phục bằng **Protected Tokens Whitelist** (cấm cắt số, tiền tệ, mã luật, tên bảng/cột SQL, từ phủ định) + chỉ kích hoạt nén ML khi prompt `> 500 tokens`.
2. **Overhead Gateway chậm hơn lợi ích:** Ép trần **`p95 < 30 ms` trên CPU** (nén cấu trúc deterministic `<2ms`, chạy song song Guardrail + Router ONNX INT8).
3. **Lệch ngôn ngữ Anh–Việt:** Dùng backbone đa ngôn ngữ (`mDeBERTa-v3` / `XLM-RoBERTa`) + tập hiệu chuẩn song ngữ.
4. **Speculative Decoding bị chậm do Acceptance Rate thấp:** Bắt buộc dùng cùng họ tokenizer (`Qwen3-0.6B → 4B/8B`) và đo rõ *Token Acceptance Rate (%)* theo từng loại task.
5. **Ôm đồm quá rộng:** Đóng khung chặt 3 Phase (dùng `llama.cpp` / `vLLM` cho tầng serving, không tự viết CUDA kernel).

### 5 Cổng Đánh giá Thành công (Đạt đủ 5/5 = Dự án xuất sắc cho CV):
1. **Cost vs. Quality Pareto:** Giảm **≥ 50–65% tổng chi phí token** trên tập hỗn hợp (`RouteLLM` + `QueryLens` + `SecureDoc-AI`) trong khi **giữ ≥ 95% Accuracy** (báo cáo kèm **PGR — Performance Gap Recovered**).
2. **Low-Latency Control Plane:** Toàn bộ Trạm 1–4 đạt **`p95 < 30 ms`** trên CPU.
3. **Security & Conformal Risk Control:** Chặn **`≥ 98%` Direct & Indirect Prompt Injection** (`FPR < 2%` trên prompt sạch); **Split-Conformal 3-Way Triage** giữ tỷ lệ route sai dưới ngưỡng $\alpha \le 0.05$.
4. **Speculative Local Speedup:** Tăng tốc **`≥ 1.6× – 2.2×` (`tok/s`)** trên cặp `Qwen3-0.6B → 4B/8B` với **Token Acceptance Rate ≥ 70%** và **`0%` suy giảm chất lượng**.
5. **Drop-in Real Proof:** Đổi đúng **1 dòng `base_url`** trong `QueryLens` và `SecureDoc-AI` (cùng 1 CLI/UI ngoài như Codex CLI / Open WebUI) chạy thông suốt End-to-End + Docker Compose 1 lệnh + `pytest` CI xanh 100%.

---

## 7. Kế hoạch Thực thi (Mini Spike 2 giờ → 3 Phase trong 3 tuần)

### Bước 0 — Mini Spike kiểm chứng (2 giờ, làm trước khi code full)
- [ ] **Spike A (Token Optimization):** Chạy thử `CacheAligner` + `SmartCrusher` + Protected-Token Compression trên `QueryLens` (40 câu) & `SecureDoc-AI` (50 câu) để kiểm chứng tỷ lệ cắt token vs giữ Accuracy `≥ 95%`.
- [ ] **Spike B (Local Speculative):** Chạy thử `llama.cpp server` với `--model-draft` (`Qwen3-0.6B` → `Qwen3-4B` trên RTX 4050 6GB hoặc `8B` trên Colab L4) đo thực tế `tok/s` và `Acceptance Rate %`.

### Phase 1 — Core Gateway & Deterministic Token Trimmer (Tuần 1, 100% CPU)
- [ ] Khởi tạo FastAPI Gateway chuẩn `/v1/chat/completions` (SSE + tools), `/v1/messages` (Anthropic adapter) và `src/mcp_server.py`.
- [ ] Cài đặt Trạm 2 & 3 bản deterministic: `CacheAligner`, `SemanticCache`, `SmartCrusher`, `Dynamic Tool Pruning (BM25)`, `Ponytail` Adaptive Output Policy (`lite/balanced/strict/off`), và `Token Waste Auditor`.
- [ ] Dựng Web Dashboard + Live Playground gọn nhẹ (hiển thị tiền tiết kiệm, KV cache alignment, latency breakdown).
- [ ] Cắm chạy thật (dogfooding) với `SecureDoc-AI`, `QueryLens` và Codex/Claude CLI.

### Phase 2 — ML Core ONNX INT8 & Conformal Calibration (Tuần 2, Colab Pro A100)
- [ ] Train & so sánh **ML Cost-Aware Router** (`Logistic Regression` → `LightGBM` → `mDeBERTa-v3/XLM-R ONNX INT8`) trên `Chatbot Arena` + song ngữ; xuất đường cong Pareto & **PGR**.
- [ ] Tích hợp **Dual-Surface Guardrail ONNX INT8** (Direct + Indirect Injection) + **OOD Anomaly Detection** + **Split-Conformal 3-Way Triage** (chuyển từ `EdgeLogic-AOI`).
- [ ] Tích hợp **Thompson Sampling Bandit + Circuit Breaker** tự né provider `429`/lag.
- [ ] Tích hợp **LLMLingua-2 ONNX INT8** kèm Protected Tokens Whitelist cho prompt dài `> 500 tokens`.

### Phase 3 — Local Speculative Serving, Shadow Eval & Benchmarks (Tuần 3)
- [ ] Kết nối nhánh Local (`llama.cpp` / `vLLM`) bật **Speculative Decoding** + **Prefix KV-Cache** + **Grammar-Constrained JSON**.
- [ ] Thêm Trạm 6 (**Async Shadow Traffic Evaluator**) chống Silent Regression.
- [ ] Chạy **Locust Load Test** (`TTFT`, `TPOT`, `tok/s`, `Acceptance Rate`, `VRAM`) + chạy bảng **Ablation 5 tầng** trực tiếp trên `SecureDoc-AI` & `QueryLens`.
- [ ] Đẩy các model ONNX INT8 lên **Hugging Face Hub**, hoàn thiện `PyTest` CI, Docker Compose & `README.md`.
