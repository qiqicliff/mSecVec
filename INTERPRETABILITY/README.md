# mSecVec — Next-Generation White-Box Interpretability Showcase

Standalone experimental evaluation, **1 architectural three-track flowchart (EN + ZH)**, **6 publication-grade vector figures** (`.pdf` + `.png`), and a compiled IEEEtran review PDF ([`tex/interpretability_showcase.pdf`](tex/interpretability_showcase.pdf)) showcasing **SecVec v0.3.8's Single-Pass Co-Emission Three-Track Architecture** and **six state-of-the-art Security-XAI presentations** plus a **6-axis Security-XAI Evaluation Scorecard**.

All metrics are computed strictly from real SecVec v0.3.8 Go telemetry, exact `TreeSHAP`, Captum `LayerIntegratedGradients`, formal benign-background AXP verification, and the mSecVec benchmark datasets (zero fabricated values).

---

## Architecture Flowcharts — Single-Pass Co-Emission Three-Track Pipeline (Where / Why / When)

### Version A (Recommended Concise Core): Code-Faithful `yaklang/secvec` v0.3.8 Core Three-Track Pipeline

#### 中文核心方法版（对应 `github.com/yaklang/secvec` 真实入口与核心结构体）
![SecVec Core Three-Track Pipeline (ZH)](figures/fig_I0_secvec_core_pipeline_zh.png)

#### English IEEE Core Version (Vector PDF: [`fig_I0_secvec_core_pipeline.pdf`](figures/fig_I0_secvec_core_pipeline.pdf))
![SecVec Core Three-Track Pipeline (EN)](figures/fig_I0_secvec_core_pipeline.png)

---

### Version B (Detailed 5-Stage Engineering View): Full Swimlane Component Decomposition

#### 中文详细五阶段版
![Single-Pass Co-Emission Three-Track Architecture (ZH)](figures/fig_I0_single_pass_three_track_zh.png)

#### English IEEE Detailed Version (Vector PDF: [`fig_I0_single_pass_three_track.pdf`](figures/fig_I0_single_pass_three_track.pdf))
![Single-Pass Co-Emission Three-Track Architecture (EN)](figures/fig_I0_single_pass_three_track.png)

---

## Visual Preview of All 6 Quantitative Modules

### Module I1 — Bipolar Mechanistic Attribution Circuits (Excitatory Attack vs. Benign Exoneration + 40 Syntax Twins)
![Module I1: Bipolar Mechanistic Attribution Circuits](figures/fig_I1_bipolar_circuit.png)

### Module I2 — Global Concept-to-Threat Monosemanticity (14 CWEs + 5 Benign Genres) & Open-Set L5FO TreeSHAP
![Module I2: Global Monosemanticity Matrix & Open-Set L5FO](figures/fig_I2_monosemantic_heatmap.png)

### Module I3 — Spurious Shortcut Forensics (Explaining 1.2% vs. 99.1% Zero-Day CVE Faithfulness)
![Module I3: Spurious Shortcut Forensics](figures/fig_I3_spurious_shortcut.png)

### Module I4 — Adversarial Explanation Stability Under 7 Obfuscations & Dual-Channel Evasion Forensics
![Module I4: Adversarial Explanation Stability](figures/fig_I4_obfuscation_stability.png)

### Module I5 — Formal Minimal Sufficient Certificates (AXP) & Zero-Retraining Test-Time Concept Intervention (TTI)
![Module I5: Formal AXP & Test-Time Intervention](figures/fig_I5_formal_axp_tti.png)

### Module I6 — Epistemic Prototype-Similarity Density & 173k Shadow Selective Abstention Frontier
![Module I6: Epistemic Uncertainty & Selective Abstention](figures/fig_I6_uncertainty_abstention.png)

---

## Summary & Main-Paper Integration Priority

| Module | Recommended Slot in `tex/main.tex` | Key Verified Result | Priority |
|---|---|---|---|
| **Arch. (I0)** (`fig_I0_single_pass_three_track`) | New Sec. II / Sec. III overview figure | Single-pass 5-stage serial spine × 3 parallel logical tracks (WHERE / WHY / WHEN) + counterfactual loop + workspace reset | **Tier 1** |
| **Scorecard** (`Table I`) | Sec. III opening table | 6-axis comparison (Warnecke EuroS&P'20 + 2025 Mechanistic/Formal XAI) | **Tier 1** |
| **I2** (`fig_I2_monosemantic_heatmap`) | **Integrated as Fig. 2** in `tex/main.tex` | **35.7×** 14-CWE diagonal specificity (`0.805` vs. `0.023`), **0.0018** benign→attack cross-talk (**477×** pure suppressor selectivity), **0.0061** attack→suppressor leakage, L5FO unseen recall **94.7%–100.0%** (overall **99.4%**, **90.1%–93.8%** white-box TreeSHAP) | **Integrated** |
| **I1** (`fig_I1_bipolar_circuit`) | Upgrades Fig. 1 (Text Boxes) | Excitatory multi-encoded SQLi circuit + inhibitory SQL DDL exoneration (Coraza FP Rule 942350) + 40-twin tug-of-war | **Tier 1** |
| **I3** (`fig_I3_spurious_shortcut`) | **Integrated as Fig. 4** in `tex/main.tex` | Strictly symmetric 0%-location-supervision causal audit: **5.3%–8.2%** SecVec Causal SAR vs. **38.9%–99.6%** TextCNN; **100.0%** vs. **0.0%** neutral-HTTP false-alert bias; 5 diverse zero-day CVEs exact $2^L$ coalitional Shapley (**+99.7%–99.9%** strictly on each exploit vs. **100.0%** on baseline prior $v(\emptyset)$, omitting 0.0% benign MSUs) | **Integrated** |
| **I4** (`fig_I4_obfuscation_stability`) | New Sec. III-D / Sec. V-B link | **0.924–0.985** semantic threat cosine invariance across 6/7 wrappers (**0.88–0.97** Top-3 Jaccard vs. **0.00–0.20** TextCNN-IG) + orthogonal evasion forensics | **Tier 2** |
| **I5** (`fig_I5_formal_axp_tti`) | New Sec. III-E or Appendix | **200/200** alerts formally certified with **median 2 concepts** (**98.0%** sufficiency at $k{=}3$); **+7.7 pp** zero-retraining white-box TTI vs. **−2.4 pp** opaque drift | **Tier 2** |
| **I6** (`fig_I6_uncertainty_abstention`) | Upgrades Layer-3 / Appendix B | External-OOD error AUROC **0.796**, 173k shadow **0.0000%** false blocks (native **0.17%** `REVIEW`), and **1,000/1,000 (100%)** safe abstention on truncated HTTP captures | **Tier 2 / App.** |

## Reproducibility

```bash
# 1. Extract real Go SecVec v0.3.8 telemetry
cd scripts/go_telemetry && go run -tags minirehs_regions main.go

# 2. Compute quantitative modules & authoritative 0%-supervision causal Shapley shortcut audit -> results/interp_showcase.json
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_interp_experiments.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/run_shapley_shortcut_audit.py

# 3. Render both Core & Detailed Three-Track flowcharts (EN + ZH) and all 6 module figures
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_core_pipeline_flowchart.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_architecture_flowchart.py
/root/.zrk/r26secvec/.venv/bin/python3 scripts/generate_interp_figures.py

# 4. Compile standalone showcase PDF -> tex/interpretability_showcase.pdf
cd tex && pdflatex interpretability_showcase.tex && pdflatex interpretability_showcase.tex
```
