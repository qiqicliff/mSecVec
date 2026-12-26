# mSecVec: Comprehensive Experimental Evaluation of SecVec v0.3.8

This repository contains the complete experimental scripts, verified raw JSON results, publication-grade vector figures, and **WebSpotter (NDSS 2026) / IEEEtran-formatted LaTeX report & compiled PDF** evaluating **SecVec v0.3.8** across 12 security benchmarks (310,000+ records) under pure-CPU execution.

## Repository Structure

```text
mSecVec/
├── tex/
│   ├── main.tex                  # Full IEEEtran/NDSS paper-format LaTeX report
│   ├── main.pdf                  # Compiled publication PDF
│   ├── IEEEtran.cls              # IEEEtran conference class
│   ├── Makefile                  # One-command pdflatex build
│   └── tables/                   # Auto-generated WebSpotter-style booktabs LaTeX tables
│       ├── tab1_wild_detection.tex
│       ├── tab2_http_detection.tex
│       ├── tab3_localization.tex
│       ├── tab4_longdoc_faithfulness.tex
│       ├── tab5_evasion_twins.tex
│       ├── tab6_waf_rules.tex
│       ├── tab7_online_perf.tex
│       ├── tab8_wcp_shadow.tex
│       ├── tab9_ablation.tex
│       ├── tab10_csic_boundary.tex
│       ├── tab11_datasets.tex
│       └── tab12_poisoning.tex
├── figures/                      # Publication-grade vector PDF & PNG charts (WebSpotter style)
│   ├── fig2_hardneg_and_longdoc.pdf
│   ├── fig3_pca_features.pdf
│   ├── fig4_overhead_curve.pdf
│   ├── fig5_poisoning_robustness.pdf
│   ├── fig6_evasion_and_faithfulness.pdf
│   ├── fig7_latency_and_scaling.pdf
│   └── fig8_ablation_matryoshka.pdf
├── scripts/                      # Full reproducible experiment & plotting pipeline
│   ├── exp1_offline_detection.py # Exp 1: Wild-GitHub, Hard-Neg FPR, External-OOD, L5FO, Cross-Site HTTP
│   ├── exp2_explainability.py    # Exp 2: WebSpotter-parity Localization, 54KB Needles, Causal Faithfulness
│   ├── exp3_robustness.py        # Exp 3: Detection/Localization Label Poisoning (0-20%), 7-Transform Evasion, Twins
│   ├── exp4_online_monitoring.py # Exp 4: Pure-CPU Latency/Scaling, Zero-Alloc, CGO/Pure Parity, 173k Shadow
│   ├── exp5_ablation.py          # Exp 5: Matryoshka (64/128/256d), White-Box Feature Groups, HTTPMulti
│   ├── exp6_waf_and_overhead.py  # Exp 6: Automated Coraza CRS v4 Rule Synthesis, Labeling Overhead Curve, CSIC
│   ├── case_audit/               # Go program emitting 3-layer white-box case audits
│   ├── generate_figures.py       # Programmatic figure builder (reads results/exp*.json)
│   └── generate_tables.py        # Programmatic LaTeX table builder (reads results/exp*.json)
└── results/                      # Verified raw experimental JSON outputs & synthesized WAF rules
    ├── exp1_offline_detection.json
    ├── exp2_explainability.json
    ├── exp2_whitebox_cases.json
    ├── exp3_robustness.json
    ├── exp4_online_monitoring.json
    ├── exp5_ablation.json
    ├── exp6_waf_and_overhead.json
    └── waf_rules/
```

## Key Experimental Highlights

| Experiment | Metric / Benchmark | Key Finding |
|---|---|---|
| **Exp 1 (Offline & OOD)** | Wild-GitHub Hard-Neg FPR | **SecVec-Released (128d): 0.00% FPR** across all 5 benign genres (vs. **62.3%–89.6%** for Coraza CRS v4) |
| **Exp 1 (Open-Set L5FO)** | 5 Held-Out CWE Families | **SecVec-Scratch (128d): 0.984 F1 / 99.4% Unseen Recall** (+5.7 pp over TextCNN-700) |
| **Exp 2 (Localization)** | Zero-Day CVE (`strat500`) | **WS+SecVec Hybrid: 0.882 F1** (+7.6 pp over WebSpotter 0.806) at **13.0× CPU speedup** |
| **Exp 2 (54 KB Needles)** | 200 Long-Doc Needles | **SecVec-128d: 200/200 (100%)** byte-span overlap vs. **0/200 (0%)** for TextCNN-700-IG |
| **Exp 2 (Faithfulness)** | Causal Deletion Flip Rate | **SecVec: 99.1% (CVE) / 93.9% (FPAD)** vs. **1.2% / 80.8%** for WebSpotter-TextCNN |
| **Exp 3 (Poisoning)** | 20% Label Corruption (Det & Loc) | Wild Det: **SecVec `0.980 F1` (`-1.2 pp`)** vs. TextCNN `0.947` (`-4.1 pp`); OOD Loc (1%): **WS+SecVec `0.900 F1`** vs. WebSpotter `0.887` |
| **Exp 3 (Evasion & Twins)** | 7-Transform Evasion + 40 Twins | **SecVec: 0.778 mean obf. recall** (+21.6 pp over Coraza PL1) & **0.978 F1** on syntax twins |
| **Exp 4 (CPU Speed)** | WCP 20k HTTP (1T / 6T) | **162 µs P50 (1,904 QPS 1T; 5,394 QPS 6T)** — **62.8× faster than Coraza PL1**, 0.009 allocs/req, 100.00% CGO/Pure-Go parity |
| **Exp 4 (Shadow Scale)** | WCP 173,924 Requests | **0.9982 F1**, **0 / 100,000** false `WOULD_BLOCK` verdicts |
| **Exp 5 (Ablation)** | White-Box vs. Opaque Sketch | White-box features alone reach **0.903 Macro-14 F1** vs. **0.323** for opaque sketch alone |
| **Exp 6 (WAF Rules)** | Coraza CRS v4 + Auto-Rules | **+WS+SecVec Hybrid (1%)**: FPAD `0.957 F1` (`+23.2 pp` Rec, `0.43%` FPR), CVE **`0.998 F1`** (`+11.7 pp` Rec, `0.32%` FPR); zero-shot `+SecVec-Released`: `+14.7 pp` FPAD Rec (`0.50%` FPR) |

## Building the LaTeX Report

```bash
cd tex && make
```

To regenerate all figures and LaTeX tables directly from `results/exp*.json`:

```bash
python3 scripts/generate_figures.py
python3 scripts/generate_tables.py
```
