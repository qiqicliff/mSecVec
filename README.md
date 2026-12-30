# mSecVec: Experimental Evaluation of SecVec v0.3.8

This repository contains the reproducible experimental scripts, verified raw JSON results, publication-grade vector figures, and **IEEEtran-formatted LaTeX report & compiled PDF** ([`tex/main.pdf`](tex/main.pdf)) evaluating **SecVec v0.3.8** across 10 security benchmarks (280,000+ records) under pure-CPU execution.

## Paper Structure & Causal Evaluation Protocol

- **Native Zero-Location-Supervision Interpretability, Causally Verified Detection (`C-Rec`) & Joint Request+Span Attribution (`JF-Rec`):** Every section pairs standard detection metrics with **Causally Verified Detection (`C-Rec`)**—requiring a true detection to (1) flag the attack request, (2) clear when ground-truth malicious payloads are removed (`Persist ↓`), and (3) clear neutral or identically wrapped benign counterparts (`BlkFPR ↓` / `WrapFPR ↓`)—and **Joint Request+Span Attribution Recall (`JF-Rec`)** on HTTP benchmarks requiring the natively emitted wire span to directly overlap ground-truth malicious payload bytes. This separates genuine payload comprehension from single-site route memorization and format over-triggering.
- **Unified Method Naming & Zero Redundancy (9 Figures, 11 Tables):**
  1. **White-Box Interpretability & Post-Perturbation Causal Faithfulness (Sec. III):**
     - *Sec. III-A (Native Output & Full-Corpus Audit):* Visual 3-column glass-box audit across 8 strictly unseen Zero-Day CVEs + 1 hard-negative benign SQL DDL contrast sample (Table I), paired with the full-corpus audit of 45,966 native alerts (Fig. 1; span compactness and HTTP carrier distributions in Appendix A, Fig. 8).
     - *Sec. III-B (Global Monosemanticity):* 19×21 CWE/suppressor concept activation matrix & Open-Set L5FO exact `TreeSHAP` (Fig. 2).
     - *Sec. III-C (Long-Doc Localization & Post-Perturbation Faithfulness Audit):* Decoupled 54 KB long-document needle detection & byte-span localization table (Table II), paired with a dedicated Causal Faithfulness & Post-Perturbation Core-Attribution Audit (Table III, Fig. 3) decomposing 100% of benign and malicious verdicts under Deletion (`x_del`) and Insertion (`x_ins`).
  2. **Comparative Detection Evaluation (Sec. IV):** Offline payload detection with causal verification (`BlkFPR`, `C-Rec`) across 5 hard-negative developer genres, 14-class CWE Macro-F1, External-OOD, and Open-Set L5FO (Table IV, Fig. 4); multi-field HTTP detection pairing raw metrics with Causally Verified Recall (`C-Rec`) and Joint Request+Span Attribution (`JF-Rec`) across `WCP 20k`, `FPAD`, `FPAD-OOD`, and zero-day `CVE` (Table V).
  3. **Robustness Evaluation (Sec. V):** Detection-level training-label poisoning (0%–20%) with causal verification at 20% noise (Fig. 5, Table VI); 8,000-request paired benign-wrapper adversarial obfuscation audit across 7 transforms (`C-Rec`, `WrapFPR`, `PairF1`) plus 40 syntax/protocol twins (Table VII, Fig. 6).
  4. **White-Box Feature-Space & Context Ablation Study (Sec. VI):** Controlled 3-seed ablations of 128d `PVec2x` feature groups, Matryoshka prefix width (64d / 128d / 256d), and `HTTPMulti` context augmented with hard-negative prose FPR, null-boundary integrity (`BlkFPR`), exact `TreeSHAP` white-box attribution (`WB-SHAP`, `SecSHAP`), and `CVE C-Rec / JF-Rec` (Table VIII, Fig. 7).
- **Appendices (Appendices A–D):** Native wire-span compactness and HTTP carrier breakdown across 44,299 HTTP alerts (Appendix A; Fig. 8), pure-CPU latency, multi-core scaling, and Go heap allocation overhead (Appendix B; Table IX, Fig. 9), 173,924-request WCP production shadow triage (Appendix C; Table X), and dataset statistics (Appendix D; Table XI).

## Key Experimental Highlights

| Section | Benchmark / Metric | Key Verified Finding |
|---|---|---|
| **Sec. III-A (Native Audit)** | 45,966 Native Alerts (5 Full Corpora, 0% Loc. Labels) | **99.3%** direct wire/byte span emission (median 55–76 B, 20.8%–27.1% of wire bytes); **100.0%** white-box Top-1 & Top-3 drivers; **84.9%** built-in counterfactual driver drop (**96.3%** CVE); **96.5%** wire-span mask verdict flip (**97.4%** HTTP, **100.0%** WCP) |
| **Sec. III-B–C (XAI & Causal)** | Monosemanticity, 54 KB Needles & Post-Perturbation Audit | **35.7×** CWE specificity & **477×** suppressor selectivity; **200/200** 54 KB needle overlap (vs. **0/200** WebSpotter); **99.2%–100.0%** genuine payload-driven `InsKeep` & **100%** genuine payload-absence `DelFlip` (vs. WebSpotter's raw `InsKeep=1.000` exposed as **99.4%–100.0%** vacuous mask/default-attack artifact and FPAD `DelFlip=0.808` as **100%** memorized route whitelist) |
| **Sec. IV (Payload & HTTP)** | Wild-GitHub, External-OOD, L5FO, WCP 20k & HTTP `C-Rec`/`JF-Rec` | **SecVec: 0.988 F1, 0.00% FPR** on 5 hard-negative genres (vs. **62.3%** Coraza), **0.700 / 0.970 `C-Rec`** on Wild-GitHub (vs. **0.000** for TF-IDF+LR, FastText, TextCNN at **100% `BlkFPR`**); **0.909 F1 / 0.33% FPR** External-OOD; **0.984 F1** Open-Set L5FO; **0.998 F1 / 0.14% FPR** on cross-site WCP 20k; **HTTP `C-Rec`: 0.818 / 0.814 / 0.860** and **Joint Request+Span `JF-Rec`: 0.810 / 0.814 / 0.852** (FPAD / OOD / CVE) vs. **0.000** for single-site TextCNN/WebSpotter |
| **Sec. V (Robustness)** | 20% Poisoning, 8k Paired Evasion & Syntax Twins | Wild-GitHub 20% poisoning: **SecVec `0.980 F1` (`0.193 C-Rec`, `32.7% BlkFPR`)** vs. TF-IDF+LR (`0.945`, `0.000 C-Rec`, `100% BlkFPR`) and TextCNN (`0.947`, `0.000 C-Rec`); 8,000-request paired obfuscation: **SecVec `0.777 Mean-7 C-Rec` (`0.1% WrapFPR`, `0.851 PairF1`)** vs. Coraza (`0.562`) and TextCNN (`0.332`, `37.2% WrapFPR`, `100% SOAP WrapFPR → 0.000 C-Rec`); **0.978 F1 (5.6% FPR)** on syntax twins |
| **Sec. VI (Ablation)** | White-Box Groups, Null Integrity & `TreeSHAP` | Removing all white-box dims drops L5FO `0.984 → 0.333`, spikes `BlkFPR → 98.6%`, and collapses `SecSHAP → 0.0%`; dropping greybox+sketch (`100d`) breaks null calibration (`BlkFPR: 0.0% → 75.8%`); dropping encoding/syntax (`119d`) raises Prose FPR +60% relative (`3.3% → 5.3%`) & lowers `SecSHAP` (`56.3% → 50.9%`); dropping attack primitives or suppressors slashes `SecSHAP` to `17.5%` / `29.0%`, confirming Full `128d PVec2x` is strictly optimal |
| **App. B–C (Systems)** | Pure-CPU Latency, Scaling & 173k Shadow | **162 µs P50** (5,394 QPS on 6 cores, 0.009 allocs/req, 320 MB RSS, 100% CGO/Pure-Go parity); **0 / 100,000** false `WOULD_BLOCK` verdicts |

## Rebuilding Audit Data, Tables, Figures, and PDF

```bash
cd scripts/native_explain_audit && go run -tags minirehs_regions main.go && cd ../..
/root/.zrk/r26secvec/.venv/bin/python3 scripts/exp2_faithfulness_attribution_audit.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/exp_causal_grounded_audit.py --part fast
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_poison_causal_parallel.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_causal_upgrade_audit.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_tables.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_figures.py
cd tex && pdflatex main.tex && pdflatex main.tex
```
