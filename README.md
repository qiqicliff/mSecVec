# mSecVec: Experimental Evaluation of SecVec v0.3.8

This repository contains the reproducible experimental scripts, verified raw JSON results, publication-grade vector figures, and **IEEEtran-formatted LaTeX report & compiled PDF** ([`tex/main.pdf`](tex/main.pdf)) evaluating **SecVec v0.3.8** across 10 security benchmarks (280,000+ records) under pure-CPU execution.

## Paper Structure & Evaluation Protocol

- **Native Zero-Location-Supervision Interpretability Standard:** SecVec's primary interpretability showcase (Sec. III-A) evaluates **SecVec v0.3.8's native single-pass raw output** directly—without WebSpotter comparison or MSU location supervision—pairing 8 unseen Zero-Day CVEs + 1 hard-negative benign contrast sample (Table I) with a full-corpus native audit across all **45,966 native alerts** from 52,746 attacks across five benchmarks (Fig. 1; detailed wire-span compactness and HTTP carrier distributions in Appendix A, Fig. 9). Comparative faithfulness and causal shortcut audits against WebSpotter (Sec. III-C/D) strictly follow the symmetric 0%-location-supervision protocol in [`INTERPRETABILITY/`](INTERPRETABILITY/).
- **Unified Method Naming & Transparent Baselines:** Every comparative and robustness experiment evaluates one canonical configuration per baseline (`Coraza CRS v4 (PL1)`, `TF-IDF + LR`, `FastText`, `TextCNN`, and `WebSpotter`, plus `Bi-LSTM` as a runtime reference in Appendix B) alongside unified `SecVec` (`128d PVec2x` for payloads, native `HTTPDetector` for zero-supervision HTTP benchmarks, and `248d HTTPMulti` for supervised in-domain HTTP detection).
- **Main-Body Sections (Sections III–VI):**
  1. **White-Box Interpretability & Causal Faithfulness (Sec. III):**
     - *Sec. III-A (Native Output & Full-Corpus Audit):* Visual 3-column glass-box audit across 8 strictly unseen Zero-Day CVEs + 1 hard-negative benign SQL DDL contrast sample mapping untouched `raw` HTTP fields → color-shaded activated white-box vector dimensions (core + general) → SecVec's native attribution output (Table I), linked directly to the full-corpus audit of 45,966 native alerts (Fig. 1) with concise wire-span compactness/carrier takeaways (detailed in Appendix A).
     - *Sec. III-B (Global Monosemanticity):* 19×21 CWE/suppressor concept activation matrix & Open-Set L5FO exact `TreeSHAP` (Fig. 2).
     - *Sec. III-C (Long-Doc & Causal Faithfulness):* 54 KB needle byte-span localization and Deletion Flip / Insertion Keep faithfulness (Table II, Fig. 3).
     - *Sec. III-D (Shortcut Forensics):* 2-panel zero-location-supervision causal shortcut audit (Fig. 4).
  2. **Comparative Detection Evaluation (Sec. IV):** Offline payload detection across 5 hard-negative developer genres, 14-class CWE Macro-F1, External-OOD, and Open-Set L5FO (Table III, Fig. 5); multi-field HTTP detection across cross-site production `WCP 20k`, `FPAD`, `FPAD-OOD`, and zero-day `CVE` (Table IV).
  3. **Robustness Evaluation (Sec. V):** Detection-level training-label poisoning from 0%–20% on Wild-GitHub, FPAD, and FPAD-OOD (Fig. 6, Table V); 7-transform adversarial obfuscation evasion and 40 paired syntax/protocol twins (Table VI, Fig. 7).
  4. **White-Box Feature-Space & Context Ablation Study (Sec. VI):** Controlled, split-retrained ablations of payload white-box coordinate groups (128d `PVec2x`), Matryoshka prefix width (64d / 128d / 256d), and multi-field HTTP global vs. local context (248d `HTTPMulti`) (Table VII, Fig. 8).
- **Appendices (Appendices A–D):** Native wire-span compactness and HTTP carrier breakdown across 44,299 HTTP alerts (Appendix A; Fig. 9), pure-CPU single-thread latency, multi-core scaling, and Go heap allocation overhead (Appendix B; Table VIII, Fig. 10), 173,924-request WCP production shadow triage (Appendix C; Table IX), and dataset statistics (Appendix D; Table X).

## Key Experimental Highlights

| Section | Benchmark / Metric | Key Verified Finding |
|---|---|---|
| **Sec. III-A (Native Audit)** | 45,966 Native Alerts (5 Full Corpora, 0% Loc. Labels) | **99.3%** direct wire/byte span emission (median 55–76 B, 20.8%–27.1% of wire bytes); **100.0%** white-box Top-1 & Top-3 drivers; **84.9%** built-in counterfactual driver drop (**96.3%** CVE); **96.5%** wire-span mask verdict flip (**97.4%** HTTP, **100.0%** WCP) |
| **Sec. III-B–D (XAI & Causal)** | Monosemanticity, 54 KB Needles & Shortcut Audit | **35.7×** CWE specificity & **477×** suppressor selectivity; **200/200** 54 KB needle overlap (vs. **0/200** WebSpotter); Deletion Flip **99.1%** (CVE) vs. **1.2%**; Causal SAR **5.3%–8.2%** vs. **38.9%–99.6%** |
| **Sec. IV (Payload & HTTP)** | Wild-GitHub, External-OOD, L5FO & WCP 20k | **SecVec: 0.988 F1, 0.00% FPR** on 5 hard-negative genres (vs. **62.3%** Coraza); **0.909 F1 / 0.33% FPR** External-OOD; **0.984 F1** Open-Set L5FO; **0.998 F1 / 0.14% FPR** on cross-site WCP 20k (vs. **100% FPR** FPAD-trained TextCNN/TF-IDF) |
| **Sec. V (Robustness)** | 20% Detection Poisoning, Evasion & Twins | Wild-GitHub 20% poisoning: **SecVec `0.980 F1` (`−1.2 pp`)** vs. TF-IDF+LR (`−2.8 pp`) and TextCNN (`−4.1 pp`); **0.778** mean obfuscated recall (`Ghost16` UTF-16 remains 27.6%); **0.978 F1 (5.6% FPR)** on syntax twins |
| **Sec. VI (Ablation)** | White-Box Groups, Matryoshka & `HTTPMulti` | Removing all white-box annotations drops Open-Set L5FO `0.984 → 0.333` & Macro-14 `−57.1 pp`; `128d` outperforms `64d`/`256d` on L7 OOD; global + local HTTP context improves multi-class Macro-F1 across FPAD, FPAD-OOD, and CVE |
| **App. B–C (Systems)** | Pure-CPU Latency, Scaling & 173k Shadow | **162 µs P50** (5,394 QPS on 6 cores, 0.009 allocs/req, 320 MB RSS, 100% CGO/Pure-Go parity); **0 / 100,000** false `WOULD_BLOCK` verdicts |

## Rebuilding Audit Data, Tables, Figures, and PDF

```bash
cd scripts/native_explain_audit && go run -tags minirehs_regions main.go && cd ../..
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_tables.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_figures.py
cd tex && pdflatex main.tex && pdflatex main.tex
```
