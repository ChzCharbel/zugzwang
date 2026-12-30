# Experiment Log

> Living engineering registry for **Zugzwang**. Every ablation, training run, quantization export, and serving load test is logged here with reproducible metadata before updating `README.md`.

---

## Run Registry (ML Benchmarks — Locked 500-Puzzle Test Set)

| Run ID | Date | Git Commit | Stage / Experiment | Model | Representation | JSON Valid (%) | Legal Move (%) | Exact Match (%) | Avg CPL (↓) | Motif F1 (↑) | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `EXP-00` | 2026-12-29 | `d69c24e` | Base Zero-Shot | `Qwen2.5-3B-Instruct` (`Q4_K_M`) | `raw_fen` | 57.0% | 1.2% | 0.0% | 1301.8 | 0.039 | Baseline (`p95: 1168 ms`) |
| `EXP-01` | 2026-12-29 | `d69c24e` | Board Repr Ablation | `Qwen2.5-3B-Instruct` (`Q4_K_M`) | `fen_plus_ascii` | 62.6% | 1.4% | 0.0% | 1307.3 | 0.050 | +5.6pp JSON, +28% rel Motif F1; still fails legality zero-shot (`p95: 1518 ms`) |
| `EXP-02` | 2026-12-30 | `0ea6c47` | Frontier Reference | `gemini-3.5-flash-lite` | `fen_plus_ascii` | 81.0% | 71.2% | 31.8% | 510.0 | 0.266 | Frontier ceiling (`p50: 1077 ms`, `p95: 5380 ms`) |
| `EXP-03` | TBD | — | Stage 1 SFT (`QLoRA`) | `Qwen2.5-3B-Instruct` | Best of `EXP-00/01` | — | — | — | — | — | Champion candidate |
| `EXP-04` | TBD | — | Stage 2 `GRPO`/`DPO` | `EXP-03` merged | Best of `EXP-00/01` | — | — | — | — | — | Champion candidate |
| `EXP-05` | TBD | — | Quantization Check | `EXP-04` (`AWQ`/`GGUF`) | Best of `EXP-00/01` | — | — | — | — | — | Check `NFR-04` |

---

## Serving & Load-Test Registry (`k6`)

| Bench ID | Date | Environment | Inference Backend | Quantization | Traffic Mix (Hit/Miss) | VUs | RPS | p50 (ms) | p95 (ms) | p99 (ms) | Guardrail Retries (%) | Notes |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `SRV-01` | TBD | Local (GTX 1650 Ti) | `llama.cpp` | `GGUF Q4_K_M` | 50% / 50% | — | — | — | — | — | — | Local dev smoke |
| `SRV-02` | TBD | AWS `g5.xlarge` | `vLLM` | `AWQ` / `FP8` | 50% / 50% | — | — | — | — | — | — | Production benchmark |
| `SRV-03` | TBD | AWS `g5.xlarge` | `vLLM` | `AWQ` / `FP8` | 0% / 100% (cold) | — | — | — | — | — | — | Worst-case stress test |

---

## Detailed Experiment Notes

### [EXP-00 & EXP-01] Base Qwen2.5-3B-Instruct Zero-Shot Ablation (`raw_fen` vs `fen_plus_ascii`)
- **Date:** 2026-12-29
- **Commit / Config:** `d69c24e` / `configs/eval.yaml` (Stockfish 19, `depth=12`, `nodes=50000`, `threads=1`)
- **Dataset:** `data/processed/test.jsonl` (500 puzzles, SHA-256 `64af9337...b1edb`, 125 per Elo band)
- **Hardware & Cost:** Local `NVIDIA GeForce GTX 1660 Ti (6 GB)` via `llama.cpp` CUDA 12.4 (`$0.00` AWS spend, ~20.5 min total for 1,000 inferences)
- **Hypothesis:** Adding an explicit 8×8 labeled ASCII board (`fen_plus_ascii`) improves spatial grounding over raw FEN alone.
- **Results:**
  - Reports: `reports/exp00_qwen3b_base_raw_fen.json` & `reports/exp01_qwen3b_base_fen_plus_ascii.json`
  - `fen_plus_ascii` improved strict JSON validity (`57.0% -> 62.6%`, `+5.6 pp`), Motif F1 (`0.039 -> 0.050`, `+28%` rel.), and overall reward (`0.094 -> 0.104`) at a `+350 ms` p95 latency cost (~120 extra input tokens).
  - **Key finding:** Zero-shot prompting hits a hard wall on move legality (`1.2%`–`1.4%` legal, `0.0%` exact match), providing direct empirical justification for Stage 1 SFT (`QLoRA`) and Stage 2 Stockfish-verified alignment (`GRPO`/`DPO`).
- **Decision:** Keep `fen_plus_ascii` as primary representation for M2 SFT (and re-verify ablation post-SFT in `EXP-03`).

### [EXP-02] Frontier Reference Baseline (`gemini-3.5-flash-lite`, `fen_plus_ascii`)
- **Date:** 2026-12-30
- **Commit / Config:** `0ea6c47` / `configs/eval.yaml` (Stockfish 19, `depth=12`, `nodes=50000`, `threads=1`)
- **Dataset:** `data/processed/test.jsonl` (500 puzzles, SHA-256 `64af9337...b1edb`, 125 per Elo band)
- **Hardware & Cost:** Gemini API Free Tier (`12 RPM`, resumable JSONL cache across 2 sessions; `$0.00` spend)
- **Results:**
  - Report: `reports/exp02_gemini_3_5_flash_lite_fen_plus_ascii.json`
  - Overall: `81.0%` JSON valid, `71.2%` legal moves, `31.8%` exact puzzle match, `510.0 cp` avg CPL, `0.266` Motif F1, `0.474` avg total reward (`p50: 1,077 ms`, `p95: 5,380 ms`).
  - **Difficulty calibration confirmed across Elo bands (Exact Match):** `1000-1400: 41.6%` → `1400-1800: 38.4%` → `1800-2200: 24.8%` → `2200+: 22.4%`.
  - **Key finding:** Even a frontier cloud model drops `19%` on strict JSON schema and `28.8%` on move legality zero-shot with `5.4 s` p95 tail latency—setting a clear target for our Stage 1 + Stage 2 fine-tuned 3B model to beat on schema, legality, motif F1, and tail latency.
- **Decision:** M1 baselines complete. Proceed to **M2 (Stage 1 QLoRA SFT on Amazon SageMaker `ml.g5.xlarge`)**.

### Template (Copy for each new run)
```markdown
### [EXP-XX] Title
- **Date:** YYYY-MM-DD
- **Commit / Config:** `<sha>` / `configs/<file>.yaml`
- **Hardware & Cost:** e.g., `AWS g5.xlarge Spot — 2.1 hrs (~$0.85)`
- **Hypothesis:** What we expect to improve and why.
- **Results:** Link to `reports/<run_id>.json` + key deltas vs. previous champion.
- **Qualitative Error Analysis (10 samples):** Main failure modes observed.
- **Decision:** Promote / Reject / Iterate.
```
