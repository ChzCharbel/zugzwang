# Experiment Log

> Living engineering registry for **Zugzwang**. Every ablation, training run, quantization export, and serving load test is logged here with reproducible metadata before updating `README.md`.

---

## Run Registry (ML Benchmarks — Locked 500-Puzzle Test Set)

| Run ID | Date | Git Commit | Stage / Experiment | Model | Representation | JSON Valid (%) | Legal Move (%) | Exact Match (%) | Avg CPL (↓) | Motif F1 (↑) | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `EXP-00` | TBD | — | Base Zero-Shot | `Qwen2.5-3B-Instruct` | `raw_fen` | — | — | — | — | — | Baseline |
| `EXP-01` | TBD | — | Board Repr Ablation | `Qwen2.5-3B-Instruct` | `fen_plus_ascii` | — | — | — | — | — | Compare vs `EXP-00` |
| `EXP-02` | TBD | — | Frontier Reference | `Gemini Flash` | `fen_plus_ascii` | — | — | — | — | — | Cost/Quality ceiling |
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
