# mSecVec: Experimental Evaluation of SecVec v0.3.8

This repository contains the reproducible experimental scripts, verified raw JSON results, publication-grade vector figures, and **IEEEtran / WebSpotter (NDSS 2026)-formatted LaTeX report & compiled PDF** evaluating **SecVec v0.3.8** across 10 security benchmarks (280,000+ records) under pure-CPU execution.

## Paper Structure & Evaluation Design

- **Unified Method Naming & Standard Baselines:** Every comparative and robustness experiment evaluates **one unified standalone `SecVec` configuration** against **one standard reference version per baseline** (`Coraza CRS v4` at default PL1, `TF-IDF + LR`, `FastText`, `TextCNN`, `WebSpotter` [IG + Nomic-137M + RF], plus post-hoc explainers `VG`, `IG`, `CADE`, `LIME`, `KernelSHAP`, and `CLS`). Internal SecVec variants appear exclusively in the White-Box Feature-Space Ablation Study.
- **Core Main-Body Sections (Sections III–VI):**
  1. **White-Box Interpretability & Causal Faithfulness (Sec. III):** 3-layer white-box case audit (`Where` + `Why` + `When to Abstain`), 2D PCA feature separation, 54 KB long-document needle byte-span localization, and Deletion Flip / Insertion Keep causal faithfulness.
  2. **Comparative Evaluation (Sec. IV):** Offline payload detection, 5-genre hard-negative FPR, External-OOD, Open-Set L5FO, multi-field HTTP detection (`WCP 20k`, `FPAD`, `FPAD-OOD`, `CVE`), and standalone malicious payload localization.
  3. **Robustness Evaluation (Sec. V):** Detection-level and localization-level training label poisoning (0%–20%), 7-transform adversarial obfuscation evasion, and paired syntax/protocol twins.
  4. **White-Box Feature-Space Ablation Study (Sec. VI):** Focused unconfounded ablations of SecVec's core payload white-box annotations (attack primitives, benign purity/suppressors, encoding/lexical balance vs. opaque sketch), HTTP field structural annotations (peer competition, semantic role, cross-track evidence, shape/decode fit), and Matryoshka prefix width (64d/128d/256d).
- **Appendices (Appendices A–E):** Pure-CPU latency/multi-core scaling/memory & GC allocation overhead, 173,924-request WCP shadow deployment, downstream automated Coraza WAF rule synthesis, labeling-overhead sensitivity curves (0.5%–100%), and dataset statistics.

## Key Experimental Highlights

| Section | Benchmark / Metric | Key Finding |
|---|---|---|
| **Sec. III (Interpretability)** | 54 KB Needles & Causal Faithfulness | **SecVec: 200/200 (100%)** exact byte-span overlap (vs. **0/200** for WebSpotter TextCNN+IG); Deletion Flip **99.1%** (CVE) / **93.9%** (FPAD) vs. **1.2% / 80.8%** |
| **Sec. IV (Payload Det.)** | Wild-GitHub, External-OOD, Open-Set L5FO | **SecVec: 0.988 F1, 0.00% FPR** across all 5 hard-negative genres (vs. **62.3%** Coraza CRS v4); **0.886** Macro-14 (+13.6 pp over TextCNN); **0.984** Open-Set L5FO F1 (+5.7 pp over TextCNN) |
| **Sec. IV (HTTP Det.)** | Cross-Site Production WCP 20k & FPAD-OOD | **SecVec: 0.998 F1 / 0.14% FPR** on WCP 20k (vs. **100% FPR** for FPAD-trained TextCNN/TF-IDF and **29.7% FPR** for Coraza); **0.997** on FPAD-OOD (+0.5 pp over TextCNN) |
| **Sec. IV (Localization)** | FPAD, FPAD-OOD, Zero-Day CVE (`strat500`) | Standalone **SecVec: 0.987 / 0.966 / 0.883 F1** (+1.3 pp FPAD-OOD and **+7.7 pp CVE** over WebSpotter `0.806`) at **1.22 ms/req** (**3,769×** CPU speedup) |
| **Sec. V (Poisoning)** | 20% Label Corruption (Det & Loc) | Wild Det: **SecVec `0.980 F1` (`-1.2 pp`)** vs. TextCNN `0.947` (`-4.1 pp`); Loc: **SecVec `0.969` / `0.952`** (`-1.8 / -1.3 pp`) vs. WebSpotter `0.912` / `0.887` (`-7.5 / -6.5 pp`) |
| **Sec. V (Evasion & Twins)** | 7-Transform Obfuscation + 40 Twins | **SecVec: 0.778** mean obf. recall (+21.6 pp over Coraza, +11.5 pp over TextCNN) & **0.978 F1 (5.6% FPR)** on syntax twins (vs. 55.6%–61.1% FPR) |
| **Sec. VI (Ablation)** | White-Box Feature Annotations | Removing all white-box features collapses Open-Set L5FO `0.984 → 0.333` & Macro-14 `-57.1 pp`; removing HTTP peer-competition annotations collapses zero-day CVE `-18.5 pp` |
| **App. A–C (Systems & WAF)** | CPU Latency, 173k Shadow & WAF Rules | **162 µs P50** (5,394 QPS on 6 cores, 0.009 allocs/req, 320 MB RSS, 100% CGO/Pure-Go parity); **0 / 100,000** false `WOULD_BLOCK`; standalone `+SecVec` WAF rules hit **0.997 CVE F1 at 0.018% FPR** (1 FP vs. 36 FPs for WebSpotter) |

## Rebuilding Tables, Figures, and PDF

```bash
python3 scripts/generate_tables.py
python3 scripts/generate_figures.py
cd tex && make
```
