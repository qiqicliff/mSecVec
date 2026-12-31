# mSecVec: Experimental Evaluation of SecVec v0.3.8

This repository contains the reproducible experimental scripts, verified raw JSON results, publication-grade vector figures, and **IEEEtran-formatted LaTeX report & compiled PDF** ([`tex/main.pdf`](tex/main.pdf)) evaluating **SecVec v0.3.8** across 8 security benchmarks (250,000+ evaluation records) under pure-CPU execution.

## Paper Structure & Causal Evaluation Protocol

- **Native Zero-Location-Supervision Interpretability, Causally Verified Detection (`C-Rec`) & Joint Request+Span Attribution (`JF-Rec`):** Every section pairs standard detection metrics with **Causally Verified Detection (`C-Rec`)**—requiring a true detection to (1) flag the attack request, (2) clear when ground-truth malicious payloads are removed (`Persist ↓`), and (3) clear neutral or identically wrapped benign counterparts (`BlkFPR ↓` / `WrapFPR ↓`)—and **Joint Request+Span Attribution Recall (`JF-Rec`)** on HTTP benchmarks requiring the natively emitted wire span to directly overlap ground-truth malicious payload bytes. This separates genuine payload comprehension from single-site route memorization and format over-triggering.
- **Unified Method Naming & Zero Redundancy (7 Figures, 9 Tables):**
  1. **Native White-Box Interpretability (Sec. III):**
     - *Sec. III-A (Native Output & Full-Corpus Audit):* Visual 3-column glass-box audit across 8 strictly unseen Zero-Day CVEs + 1 hard-negative benign SQL DDL contrast sample (Table I), paired with the full-corpus audit of 45,966 native alerts (Fig. 1; span compactness and HTTP carrier distributions in Appendix A, Fig. 6).
     - *Sec. III-B (Global Monosemanticity):* 19×21 CWE/suppressor concept activation matrix & Open-Set L5FO exact `TreeSHAP` (Fig. 2).
  2. **Comparative Detection Evaluation (Sec. IV):**
     - *Sec. IV-A (Base Dataset Detection):* Standard `Rec`, `FPR`, and `F1` comparison across three complete benchmarks—Wild-GitHub (3,554), WCP Multi-Site (4,000 across 268 unseen websites), and FPAD HTTP (16,197) (Table II).
     - *Sec. IV-B (Long-Document Detection):* Zero-truncation 54 KB long-document needle detection & byte-span localization across 200 embedded payloads (Table III).
     - *Sec. IV-C (Cross-Dataset & Cross-Site Generalization):* Cross-site production `WCP 20k` (556 unseen websites) and public HTTP benchmarks (`FPAD`, `FPAD-OOD`, zero-day `CVE`) with `C-Rec` and `JF-Rec` (Table IV).
  3. **Robustness Evaluation (Sec. V):** Detection-level training-label poisoning (0%–20%) on Wild-GitHub payloads and site-disjoint WCP multi-field HTTP traffic (275 train $\to$ 268 unseen websites) with paired causal verification (Fig. 3); 8,000-request paired benign-wrapper adversarial obfuscation audit across 7 transforms (`C-Rec`, `WrapFPR`, `PairF1`) plus 40 syntax/protocol twins (Table V, Fig. 4).
  4. **White-Box Feature-Space & Context Ablation Study (Sec. VI):** Controlled 3-seed ablations across three core benchmarks (`Wild-GitHub`, `WCP Multi-Site`, and `CVE Zero-Day`) covering 128d `PVec2x` feature groups, Matryoshka prefix width (64d / 128d / 256d), and 248d `HTTPMulti` context with simplified, intuitive diagnostics (`Prose FPR`, `CWE-14 F1`, `Blank FPR`, unified `Concept SHAP`, `WCP FPR/C-Rec/Neut`, and `CVE Macro/C-Rec/JF-Rec`) (Table VI, Fig. 5).
- **Appendices (Appendices A–D):** Native wire-span compactness and HTTP carrier breakdown across 44,299 HTTP alerts (Appendix A; Fig. 6), pure-CPU latency, multi-core scaling, and Go heap allocation overhead (Appendix B; Table VII, Fig. 7), 173,924-request WCP production shadow triage (Appendix C; Table VIII), and dataset statistics (Appendix D; Table IX).

## Key Experimental Highlights

| Section | Benchmark / Metric | Key Verified Finding |
|---|---|---|
| **Sec. III-A (Native Audit)** | 45,966 Native Alerts (5 Full Corpora, 0% Loc. Labels) | **99.3%** direct wire/byte span emission (median 55–76 B, 20.8%–27.1% of wire bytes); **100.0%** white-box Top-1 & Top-3 drivers; **84.9%** built-in counterfactual driver drop (**96.3%** CVE); **96.5%** wire-span mask verdict flip (**97.4%** HTTP, **100.0%** WCP) |
| **Sec. III-B (Global XAI)** | Monosemanticity & Open-Set L5FO `TreeSHAP` | **35.7×** CWE attack-primitive specificity & **477×** hard-negative benign-suppressor selectivity; **90.1%–93.8%** of Open-Set L5FO positive decision mass originates from universal white-box structural invariants |
| **Sec. IV (Base, 54 KB & Cross-Dataset)** | Wild-GitHub, WCP Multi-Site, FPAD, 54 KB Needles, WCP 20k & HTTP `C-Rec`/`JF-Rec` | **Base datasets (`Rec/FPR/F1`):** Wild-GitHub **0.992 in-domain / 0.988 native F1 (0.00% FPR)** vs. **62.28% FPR** Coraza; WCP Multi-Site (268 unseen sites) **0.989 in-domain / 0.979 native F1 (0.20% FPR)** vs. **2.05%** TextCNN & **28.20%** Coraza; FPAD **0.997 in-domain / 0.904 native F1 (0.00% FPR)**; **Long documents:** **200/200** 54 KB needle detection & byte-span overlap (vs. **0/200** truncated WebSpotter); **Cross-dataset:** **0.998 F1 / 0.14% FPR** on cross-site WCP 20k; **HTTP `C-Rec`: 0.818 / 0.814 / 0.860** and **Joint Request+Span `JF-Rec`: 0.810 / 0.814 / 0.852** (FPAD / OOD / CVE) vs. **0.000** for single-site TextCNN/WebSpotter |
| **Sec. V (Robustness)** | 20% Poisoning (Wild-GH & WCP), 8k Paired Evasion & Twins | 20% poisoning: Wild-GitHub **SecVec `0.980 F1` (`0.193 C-Rec`)** vs. TF-IDF+LR (`0.945`, `0.000 C-Rec`) and TextCNN (`0.947`, `0.000 C-Rec`); WCP 268 unseen sites **SecVec `0.981 F1` (`0.962` paired `C-Rec`)** vs. TF-IDF+LR (`0.952`, `0.905 C-Rec`) and TextCNN (`0.949`, `0.902 C-Rec`); 8,000-request paired obfuscation: **SecVec `0.777 Mean-7 C-Rec` (`0.1% WrapFPR`, `0.851 PairF1`)** vs. Coraza (`0.562`) and TextCNN (`0.332`, `37.2% WrapFPR`, `100% SOAP WrapFPR → 0.000 C-Rec`); **0.978 F1 (5.6% FPR)** on syntax twins |
| **Sec. VI (Ablation)** | 3 Core Benchmarks: Wild-GitHub, WCP Multi-Site & CVE Zero-Day | Stripping all white-box dims drops `CWE-14 F1` (`0.894 → 0.323`), spikes `Blank FPR` (`0.0% → 98.6%`), and collapses `Concept SHAP` (`56.3% → 0.0%`); dropping greybox+sketch (`100d`) breaks null calibration (`Blank FPR → 75.8%`); dropping any white-box subgroup degrades `Prose FPR` (`3.3% → 5.3%`) or `Concept SHAP` (`17.5%–50.9%`); on HTTP, combining global+local context (`248d`) cuts unseen-site WCP FPR by over half (`0.65% → 0.30%`), preserves `0.0%` neutral alerts (vs. `100.0%` Local-Only), and leads Zero-Day CVE Macro-F1 (`0.724` vs. `0.713 / 0.696`) |
| **App. B–C (Systems)** | Pure-CPU Latency, Scaling & 173k Shadow | **162 µs P50** (5,394 QPS on 6 cores, 0.009 allocs/req, 320 MB RSS, 100% CGO/Pure-Go parity); **0 / 100,000** false `WOULD_BLOCK` verdicts |

## Rebuilding Audit Data, Tables, Figures, and PDF

```bash
cd scripts/native_explain_audit && go run -tags minirehs_regions main.go && cd ../..
/root/.zrk/r26secvec/.venv/bin/python3 scripts/exp2_faithfulness_attribution_audit.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/exp_causal_grounded_audit.py --part fast
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_poison_causal_parallel.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_causal_upgrade_audit.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_wcp_poisoning_audit.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_base_detection_fill.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_wcp_ablation.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_tables.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_figures.py
cd tex && pdflatex main.tex && pdflatex main.tex
```
