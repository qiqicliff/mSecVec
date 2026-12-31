# mSecVec: Experimental Evaluation of SecVec v0.3.8

This repository contains the reproducible experimental scripts, verified raw JSON results, publication-grade vector figures, and **IEEEtran-formatted LaTeX report & compiled PDF** ([`tex/main.pdf`](tex/main.pdf)) evaluating **SecVec v0.3.8** across 8 security benchmarks (250,000+ evaluation records) under pure-CPU execution.

## Paper Structure & Causal Evaluation Protocol

- **Native Zero-Location-Supervision Interpretability, Core-Payload Removal Verification & Causally Verified Detection (`C-Rec`):** Standard detection metrics are paired with **Core-Malicious-Payload Removal Verification** in Section IV—removing ground-truth malicious payloads from attack inputs (flipping true labels $1{\to}0$) and counting every unflipped alert strictly as a false positive (`Flip ↑`, `RmFPR ↓`, `V-Rec ↑`, `AugFPR ↓`, `AugF1 ↑`) under a single unified training corpus (`SecVec-MixTrain`)—and **Causally Verified Detection (`C-Rec`)** in Section V requiring alerts to clear on identically wrapped benign requests (`WrapFPR ↓`). This separates genuine payload comprehension from template shortcutting and wrapper over-triggering.
- **Unified Method Naming & Zero Redundancy (7 Figures, 9 Tables):**
  1. **Native White-Box Interpretability (Sec. III):**
     - *Sec. III-A (Native Output & Full-Corpus Audit):* Visual 3-column glass-box audit across 8 strictly unseen Zero-Day CVEs + 1 hard-negative benign SQL DDL contrast sample (Table I), paired with the full-corpus audit of 45,966 native alerts (Fig. 1; span compactness and HTTP carrier distributions in Appendix A, Fig. 6).
     - *Sec. III-B (Global Monosemanticity):* 19×21 CWE/suppressor concept activation matrix & Open-Set L5FO exact `TreeSHAP` (Fig. 2).
  2. **Comparative Detection Evaluation (Sec. IV — Unified Fair `SecVec-MixTrain` + Core-Payload Removal):** All learnable baselines (`TF-IDF + LR`, `FastText`, `WebSpotter`) are trained once on the exact same 39,247-sample mixed corpus matching `SecVec (Native)` (0% test overlap) and evaluated before and after ground-truth core-malicious-payload removal (unflipped alerts counted strictly as FPs):
     - *Sec. IV-A (Ordinary In-Distribution Benchmarks):* `Wild-GitHub` (3,554) and `WCP Multi-Site` (4,000 across 268 unseen websites) (Table II).
     - *Sec. IV-B (Long-Document Detection):* Zero-truncation 54 KB long-document needle detection & byte-span localization across 200 embedded payloads (Table III).
     - *Sec. IV-C (Unseen Out-of-Distribution Generalization):* Strictly unseen `FPAD` (16,197), `FPAD-OOD` (21,180), and `CVE Zero-Day` (14,836 across 499 disjoint CVEs) with zero per-dataset retraining (Table IV).
  3. **Robustness Evaluation (Sec. V):** Detection-level training-label poisoning (0%–20%) on Wild-GitHub payloads and site-disjoint WCP multi-field HTTP traffic (275 train $\to$ 268 unseen websites) with paired causal verification (Fig. 3); 8,000-request paired benign-wrapper adversarial obfuscation audit across 7 transforms (`C-Rec`, `WrapFPR`, `PairF1`) plus 40 syntax/protocol twins (Table V, Fig. 4).
  4. **Core-Module Ablation Study (Sec. VI):** Strict module ablations reporting standard `F1` and `FPR` across three balanced benchmarks (`Wild-GitHub`, `WCP Multi-Site`, `Evasion Suite`), isolating native pipeline modules (zero-truncation segmentation, per-field screening & contextual exoneration, multi-field HTTP parsing, bounded recursive decoding) and white-box feature representations (Table VI, Fig. 5).
- **Appendices (Appendices A–D):** Native wire-span compactness and HTTP carrier breakdown across 44,299 HTTP alerts (Appendix A; Fig. 6), pure-CPU latency, multi-core scaling, and Go heap allocation overhead (Appendix B; Table VII, Fig. 7), 173,924-request WCP production shadow triage (Appendix C; Table VIII), and dataset statistics (Appendix D; Table IX).

## Key Experimental Highlights

| Section | Benchmark / Metric | Key Verified Finding |
|---|---|---|
| **Sec. III-A (Native Audit)** | 45,966 Native Alerts (5 Full Corpora, 0% Loc. Labels) | **99.3%** direct wire/byte span emission (median 55–76 B, 20.8%–27.1% of wire bytes); **100.0%** white-box Top-1 & Top-3 drivers; **84.9%** built-in counterfactual driver drop (**96.3%** CVE); **96.5%** wire-span mask verdict flip (**97.4%** HTTP, **100.0%** WCP) |
| **Sec. III-B (Global XAI)** | Monosemanticity & Open-Set L5FO `TreeSHAP` | **35.7×** CWE attack-primitive specificity & **477×** hard-negative benign-suppressor selectivity; **90.1%–93.8%** of Open-Set L5FO positive decision mass originates from universal white-box structural invariants |
| **Sec. IV (Unified Fair & Payload Removal)** | In-Dist (`Wild-GH`, `WCP`), 54 KB Needles & Unseen (`FPAD`, `FPAD-OOD`, `CVE`) | All learnable baselines trained once on identical 39,247-sample `SecVec-MixTrain`: **In-Distribution:** Wild-GitHub **SecVec `0.988 F1` (`0.00% FPR`, `99.0% Flip`, `0.990 V-Rec`, `0.987 AugF1`)** vs. WebSpotter (`0.975 F1`, `0.0% Flip`, `88.0% RmFPR`, `0.927 AugF1`); WCP Multi-Site **SecVec `0.979 F1` (`0.20% FPR`, `99.8% Flip`)** alongside WebSpotter (`0.990 F1`, `99.9% Flip`); **Long documents:** **200/200** 54 KB needle overlap (vs. **0/200** WebSpotter); **Unseen OOD (0% overlap):** SecVec leads every dataset with **0.00% orig FPR**, **99.9% / 99.0% / 96.9% Flip**, **`V-Rec` 0.823 / 0.804 / 0.884**, and **`AugF1` 0.903 / 0.892 / 0.939** vs. WebSpotter (`0.788 / 0.805 / 0.789`, `15.6%–22.1% RmFPR`), FastText (`0.705 / 0.821 / 0.678`), TF-IDF+LR (`0.571 / 0.674 / 0.561`, `96.8%–97.7% RmFPR`), and Coraza (`0.813 / 0.837 / 0.922`) |
| **Sec. V (Robustness)** | 20% Poisoning (Wild-GH & WCP), 8k Paired Evasion & Twins | 20% poisoning: Wild-GitHub **SecVec `0.980 F1` (`0.193 C-Rec`)** vs. TF-IDF+LR (`0.945`, `0.000 C-Rec`) and TextCNN (`0.947`, `0.000 C-Rec`); WCP 268 unseen sites **SecVec `0.981 F1` (`0.962` paired `C-Rec`)** vs. TF-IDF+LR (`0.952`, `0.905 C-Rec`) and TextCNN (`0.949`, `0.902 C-Rec`); 8,000-request paired obfuscation: **SecVec `0.777 Mean-7 C-Rec` (`0.1% WrapFPR`, `0.851 PairF1`)** vs. Coraza (`0.562`) and TextCNN (`0.332`, `37.2% WrapFPR`, `100% SOAP WrapFPR → 0.000 C-Rec`); **0.978 F1 (5.6% FPR)** on syntax twins |
| **Sec. VI (Ablation)** | Core Modules (`F1` & `FPR` on Wild-GitHub, WCP Multi-Site & Evasion Suite) | Disabling recursive decoding collapses F1 (`0.979 → 0.271` WCP, `0.890 → 0.231` Evasion); removing multi-field HTTP parsing drops WCP F1 to `0.587` (`19.65%` FPR) and drives Evasion FPR to `50.00%`; removing per-field screening/exoneration cuts WCP F1 `-7.0 pp` (`0.909`) and raises FPR `>4×`; 700B truncation drops Wild-GitHub F1 `-6.4 pp` (`0.924`); stripping white-box features collapses F1 to `0.815 / 0.764` (`13.88% / 34.65%` FPR) |
| **App. B–C (Systems)** | Pure-CPU Latency, Scaling & 173k Shadow | **162 µs P50** (5,394 QPS on 6 cores, 0.009 allocs/req, 320 MB RSS, 100% CGO/Pure-Go parity); **0 / 100,000** false `WOULD_BLOCK` verdicts |

## Rebuilding Audit Data, Tables, Figures, and PDF

```bash
cd scripts/native_explain_audit && go run -tags minirehs_regions main.go && cd ../..
/root/.zrk/r26secvec/.venv/bin/python3 scripts/exp2_faithfulness_attribution_audit.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/exp_causal_grounded_audit.py --part fast
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_poison_causal_parallel.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_causal_upgrade_audit.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_wcp_poisoning_audit.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_unified_fair_benchmark.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_strict_ablation.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_tables.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_figures.py
cd tex && pdflatex main.tex && pdflatex main.tex
```
