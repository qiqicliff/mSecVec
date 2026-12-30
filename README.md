# mSecVec: Experimental Evaluation of SecVec v0.3.8

This repository contains the reproducible experimental scripts, verified raw JSON results, publication-grade vector figures, and **IEEEtran-formatted LaTeX report & compiled PDF** ([`tex/main.pdf`](tex/main.pdf)) evaluating **SecVec v0.3.8** across 10 security benchmarks (280,000+ records) under pure-CPU execution.

## Paper Structure & Evaluation Protocol

- **Native Zero-Location-Supervision Comparison Standard:** Following the symmetric WebSpotter vs.\ SecVec protocol established in [`INTERPRETABILITY/`](INTERPRETABILITY/), all attribution, faithfulness, and shortcut-audit comparisons evaluate native **SecVec** (0\% MSU location supervision) against **WebSpotter** (`TextCNN` + Integrated Gradients / native localization pipeline), excluding MSU-annotation-driven supervised localizer setups for SecVec.
- **Unified Method Naming & Transparent Baselines:** Every comparative and robustness experiment evaluates one canonical configuration per baseline (`Coraza CRS v4 (PL1)`, `TF-IDF + LR`, `FastText`, `TextCNN`, and `WebSpotter`, plus `Bi-LSTM` as a runtime reference in Appendix A) alongside unified `SecVec` (`128d PVec2x` for payloads, native `HTTPDetector` for zero-supervision HTTP benchmarks, and `248d HTTPMulti` for supervised in-domain HTTP detection).
- **Main-Body Sections (Sections III–VI):**
  1. **White-Box Interpretability & Causal Faithfulness (Sec. III):** Global 19×21 concept-to-threat monosemanticity & Open-Set L5FO exact `TreeSHAP` (Fig. 1), 54 KB long-document needle byte-span localization and Deletion Flip / Insertion Keep causal faithfulness (Table I, Fig. 2), and 2-panel zero-location-supervision causal shortcut forensics (Fig. 3).
  2. **Comparative Detection Evaluation (Sec. IV):** Offline payload detection across 5 hard-negative developer genres, 14-class CWE Macro-F1, cross-source External-OOD, and Open-Set L5FO (Table II, Fig. 4); multi-field HTTP detection across cross-site production `WCP 20k`, `FPAD`, `FPAD-OOD`, and zero-day `CVE` (Table III).
  3. **Robustness Evaluation (Sec. V):** Detection-level training-label poisoning from 0%–20% on Wild-GitHub, FPAD, and FPAD-OOD (Fig. 5, Table IV); 7-transform adversarial obfuscation evasion and 40 paired syntax/protocol twins (Table V, Fig. 6).
  4. **White-Box Feature-Space & Context Ablation Study (Sec. VI):** Controlled, split-retrained ablations of payload white-box coordinate groups (128d `PVec2x`), Matryoshka prefix width (64d / 128d / 256d), and multi-field HTTP global vs. local context (248d `HTTPMulti`) (Table VI, Fig. 7).
- **Appendices (Appendices A–C):** Pure-CPU single-thread latency, multi-core scaling, and Go heap allocation overhead (Appendix A; Table VII, Fig. 8), 173,924-request WCP production shadow triage (Appendix B; Table VIII), and dataset statistics (Appendix C; Table IX).

## Key Experimental Highlights

| Section | Benchmark / Metric | Key Verified Finding |
|---|---|---|
| **Sec. III (Interpretability)** | Monosemanticity, 54 KB Needles & Causal Faithfulness | **35.7×** CWE diagonal specificity & **477×** suppressor selectivity; **200/200** exact byte-span overlap on 54 KB needles (vs. **0/200** for WebSpotter); Deletion Flip **99.1%** (CVE) / **93.9%** (FPAD) vs. **1.2% / 80.8%**; Causal SAR **5.3%–8.2%** vs. **38.9%–99.6%** |
| **Sec. IV (Payload Det.)** | Wild-GitHub, External-OOD, Open-Set L5FO | **SecVec: 0.988 F1, 0.00% FPR** across all 5 hard-negative genres (vs. **62.3%** Coraza CRS v4); **0.886** 14-class Macro-F1; **0.909 F1 / 0.33% FPR** on External-OOD; **0.984 F1** on Open-Set L5FO |
| **Sec. IV (HTTP Det.)** | Cross-Site Production WCP 20k & HTTP Suites | **SecVec: 0.998 F1 / 0.14% FPR** on WCP 20k (vs. **100% FPR** for FPAD-trained TextCNN/TF-IDF and **29.7% FPR** for Coraza); **0.997** on FPAD-OOD and **1.000** on zero-day CVE |
| **Sec. V (Robustness)** | 20% Detection Poisoning, 7-Transform Evasion & Twins | Wild-GitHub 20% poisoning: **SecVec `0.980 F1` (`−1.2 pp`)** vs. TF-IDF+LR (`−2.8 pp`) and TextCNN (`−4.1 pp`); **0.778** mean obfuscated recall (+21.6 pp over Coraza; UTF-16 `Ghost16` remains 27.6%); **0.978 F1 (5.6% FPR)** on syntax twins (vs. 55.6%–61.1% FPR) |
| **Sec. VI (Ablation)** | White-Box Groups, Matryoshka & `HTTPMulti` | Removing all white-box annotations drops Open-Set L5FO `0.984 → 0.333` & Macro-14 `−57.1 pp`; `128d` outperforms `64d`/`256d` on L7 OOD; combining global + local HTTP context improves multi-class Macro-F1 across FPAD, FPAD-OOD, and CVE |
| **App. A–B (Systems)** | Pure-CPU Latency, Scaling & 173k Shadow | **162 µs P50** (5,394 QPS on 6 cores, 0.009 allocs/req, 320 MB RSS, 100% CGO/Pure-Go parity); **0 / 100,000** false `WOULD_BLOCK` verdicts |

## Rebuilding Tables, Figures, and PDF

```bash
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_tables.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_figures.py
cd tex && pdflatex main.tex && pdflatex main.tex
```
