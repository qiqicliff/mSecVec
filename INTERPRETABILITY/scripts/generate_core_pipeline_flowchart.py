#!/usr/bin/env python3
"""
Generate concise, code-faithful core architecture flowcharts (.pdf + .png)
mapping 1-to-1 to the real github.com/yaklang/secvec (v0.3.8) Go pipeline
across its three parallel logical tracks (WHERE / WHY / WHEN).

Produces:
  - figures/fig_I0_secvec_core_pipeline.{pdf,png}     (English IEEEtran version)
  - figures/fig_I0_secvec_core_pipeline_zh.{pdf,png}  (Chinese + verbatim Go API version)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = "/root/.zrk/r26secvec/mSecVec/INTERPRETABILITY"
FIG_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

NOTO_REG_PATH = "/root/.local/share/fonts/NotoSansSC-Regular.ttf"
NOTO_BOLD_PATH = "/root/.local/share/fonts/NotoSansSC-Bold.ttf"
for fp in (NOTO_REG_PATH, NOTO_BOLD_PATH):
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)

FP_ZH_REG = fm.FontProperties(fname=NOTO_REG_PATH) if os.path.exists(NOTO_REG_PATH) else fm.FontProperties(family="Droid Sans Fallback")
FP_ZH_BOLD = fm.FontProperties(fname=NOTO_BOLD_PATH) if os.path.exists(NOTO_BOLD_PATH) else FP_ZH_REG

# Cohesive palette matching mSecVec INTERPRETABILITY suite
C_NAVY    = "#1B2A4A"
C_SLATE   = "#4A5568"
C_BG_WS   = "#F8FAFC"

C_T1      = "#1F618D"   # WHERE (Ocean Blue)
C_T1_BG   = "#EEF5FB"
C_T1_HDR  = "#D6E8F7"

C_T2      = "#B03A2E"   # WHY (Crimson)
C_T2_BG   = "#FDF3F2"
C_T2_HDR  = "#FADBD8"
C_TEAL    = "#117A65"   # Causal counterfactual accent

C_T3      = "#B9770E"   # WHEN (Amber)
C_T3_BG   = "#FEF9EC"
C_T3_HDR  = "#FDEBD0"

C_OUT     = "#243447"
C_OUT_BG  = "#F4F6F9"


def add_rbox(ax, x, y, w, h, fc, ec, lw=1.0, r=0.13, ls="-", alpha=1.0, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z
    )
    ax.add_patch(p)
    return p


def add_arrow(ax, p0, p1, color, lw=1.55, ls="-", rad=0.0, ms=12, z=5, alpha=0.95):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle=f"-|>,head_length={ms*0.42:.1f},head_width={ms*0.24:.1f}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z
    )
    ax.add_patch(arr)
    return arr


def draw_text(ax, x, y, s, fontsize, color="#1A202C", ha="center", va="center",
              bold=False, mono=False, lang="en", linespacing=1.30, z=6):
    if lang == "zh" and not mono:
        fp = FP_ZH_BOLD if bold else FP_ZH_REG
        ax.text(x, y, s, fontsize=fontsize, color=color, ha=ha, va=va,
                fontproperties=fp, linespacing=linespacing, zorder=z)
    else:
        ax.text(x, y, s, fontsize=fontsize, color=color, ha=ha, va=va,
                fontweight="bold" if bold else "normal",
                family="DejaVu Sans Mono" if mono else "DejaVu Sans",
                linespacing=linespacing, zorder=z)


def draw_core_card(ax, x, y, w, h, title, api_line, desc, accent, hdr_fc, lang="en"):
    # Drop shadow
    add_rbox(ax, x + 0.045, y - 0.045, w, h, fc="#CBD5E0", ec="none", lw=0, r=0.13, alpha=0.40, z=2.5)
    # Main card
    add_rbox(ax, x, y, w, h, fc="#FFFFFF", ec=accent, lw=1.15, r=0.13, z=3.0)
    # Header strip
    hdr_h = 0.36
    add_rbox(ax, x + 0.02, y + h - hdr_h - 0.015, w - 0.04, hdr_h, fc=hdr_fc, ec="none", r=0.09, z=3.5)
    ax.plot([x + 0.03, x + w - 0.03], [y + h - hdr_h - 0.015, y + h - hdr_h - 0.015],
            color=accent, linewidth=0.65, alpha=0.55, zorder=3.8)
    draw_text(ax, x + w / 2.0, y + h - hdr_h / 2.0 - 0.01, title,
              fontsize=8.2 if lang == "en" else 8.4, color=accent, bold=True, lang=lang, z=4.5)

    # Code / API pill inside card (verbatim Go identifier from yaklang/secvec)
    api_h = 0.28
    api_y = y + h - hdr_h - 0.36
    add_rbox(ax, x + 0.10, api_y, w - 0.20, api_h, fc="#F1F5F9", ec="#CBD5E0", lw=0.65, r=0.06, z=3.8)
    draw_text(ax, x + w / 2.0, api_y + api_h / 2.0, api_line,
              fontsize=5.8 if lang == "en" else 5.75, color=C_NAVY, bold=True, mono=True, lang="en", z=4.5)

    # Concise core description
    desc_cy = y + (api_y - y) / 2.0
    draw_text(ax, x + w / 2.0, desc_cy, desc,
              fontsize=7.0 if lang == "en" else 7.15, color="#24303F", bold=False, lang=lang,
              linespacing=1.34 if lang == "zh" else 1.28, z=4.5)


def build_core_flowchart(lang="en"):
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    is_zh = (lang == "zh")
    W, H = 15.0, 7.10
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # =========================================================================
    # Concise, 100% Verbatim yaklang/secvec v0.3.8 Copy Deck
    # =========================================================================
    if not is_zh:
        main_title = "SecVec (yaklang/secvec v0.3.8) Core Three-Track Pipeline"
        sub_title = "Code-faithful single-pass architecture: one linear minirehs Ragel pass co-emits WHERE, WHY, and WHEN into a unified DetectionResult"
        ws_label = "Single-Pass Core Engine  (HTTPRegionWorkspace / embedWorkspace  ·  minirehs Ragel FSM)"

        stages = [
            ("1", "Single-Pass Scan & Projection", "prepareHTTPMulti / SplitSegments"),
            ("2", "White-Box Decision & Context", "HTTPFilter.filter | Model.Predict2x"),
            ("3", "Unified Audit & Policy", "DetectionResult → Recommend()"),
        ]

        in_hdr_http = "HTTP Wire Request"
        in_api_http = "HTTPDetector.DetectResultInto"
        in_sub_http = "1 HTTP/1.x message + HTTPInputState"

        in_hdr_pay = "Raw Payload / Long Doc"
        in_api_pay = "Model.DetectPayloadResult"
        in_sub_pay = "Arbitrary bytes (zero truncation)"

        lanes = [
            ("WHERE", "Location &\nProvenance", C_T1, C_T1_BG, C_T1_HDR),
            ("WHY", "White-Box\nDecision", C_T2, C_T2_BG, C_T2_HDR),
            ("WHEN", "Coverage &\nAbstention", C_T3, C_T3_BG, C_T3_HDR),
        ]

        cards = [
            # Track 1: WHERE
            [
                ("Wire Spans & Chain Map",
                 "resultSpans · TrackUnfencedSpan · NormRawRange",
                 "Records raw [Start, End) offsets, field\nlocation & decode Layers in one pass"),
                ("Winning Target Attribution",
                 "HTTPAttribution (Index, Location, Source)",
                 "Binds strictly to the decisive field or\nsegment (never guesses top rank)"),
            ],
            # Track 2: WHY
            [
                ("128d White-Box Projection",
                 "PVec2x / HTTPParamVector + HTTPRegionRanker",
                 "100d fixed security concepts: primitives,\nsuppressors, decode depth & peer risk"),
                ("Dual-Polarity Scoring & Review",
                 "HTTPMulti/Value · Prototypes+DeepV3+TreeV3",
                 "Balances attack primitives vs. benign\nsuppressors + context HTTPResolution"),
            ],
            # Track 3: WHEN
            [
                ("Coverage & Budget Tracking",
                 "HTTPScanStats · HTTPScanIssue",
                 "Logs capture state, framing gaps, omitted\nfields & Top-K SelectionCapped"),
                ("Epistemic & Ambiguity Gate",
                 "ProtoSimilarity < OODMinSim · summarize()",
                 "Detects OOD distance, UnknownFamily,\nAmbiguousContext & LimitedSyntax"),
            ],
        ]

        cross_up = "winning field / seg"
        cross_dn = "ProtoSim & Family"

        out_hdr = "DetectionResult  (Detached)"
        out_verdict = "Alert · Review · Family · RiskScore (RiskSource)"
        out_t1_t = "WHERE · DetectionEvidence"
        out_t1_b = "[Start, End) · Chain · Localized\nDetectionField (Location, Role, Layers)"
        out_t2_t = "WHY · TopDrivers & Causal Proof"
        out_t2_b = "DimExplanation (Attack vs. Suppressors)\nExplainPayloadEvidence2x (ValueWithoutSpan)"
        out_t3_t = "WHEN · Coverage & Recommend()"
        out_t3_b = "DetectionCoverage · 7-bit Uncertainty\nRecommend(policy) → Alert / Review / Block"
        cf_badge = "Optional Span Ablation"

    else:
        main_title = "SecVec（yaklang/secvec v0.3.8）核心三轨方法流程图"
        sub_title = "与实际项目源码一一对应：单遍 minirehs Ragel 线性扫描同步推进 WHERE / WHY / WHEN 三轨，汇总输出统一 DetectionResult"
        ws_label = "单遍核心扫描与裁决引擎（HTTPRegionWorkspace / embedWorkspace · minirehs Ragel 自动机）"

        stages = [
            ("阶段 1", "单遍扫描与白盒投影", "prepareHTTPMulti / SplitSegments"),
            ("阶段 2", "白盒空间裁决与复核", "HTTPFilter.filter | Model.Predict2x"),
            ("阶段 3", "统一审计结果与策略", "DetectionResult → Recommend()"),
        ]

        in_hdr_http = "HTTP 原始报文入口"
        in_api_http = "HTTPDetector.DetectResultInto"
        in_sub_http = "单条 HTTP 请求 + HTTPInputState"

        in_hdr_pay = "任意载荷 / 长文档入口"
        in_api_pay = "Model.DetectPayloadResult"
        in_sub_pay = "任意字节流（零截断语法分段）"

        lanes = [
            ("WHERE", "位置取证\n字节归因", C_T1, C_T1_BG, C_T1_HDR),
            ("WHY", "白盒特征\n因果裁决", C_T2, C_T2_BG, C_T2_HDR),
            ("WHEN", "覆盖边界\n拒识控制", C_T3, C_T3_BG, C_T3_HDR),
        ]

        cards = [
            # Track 1: WHERE
            [
                ("原始跨度与解码逆映射",
                 "resultSpans · TrackUnfencedSpan · NormRawRange",
                 "单遍零拷贝记录原始 [Start, End) 区间、\n字段协议位置与递归解码层数 Layers"),
                ("致警目标精确归因",
                 "HTTPAttribution (Index, Location, Source)",
                 "严格绑定实际触发告警或复核的胜出\n字段索引或分段（绝不盲猜高分字段）"),
            ],
            # Track 2: WHY
            [
                ("128维白盒特征投影与筛选",
                 "PVec2x / HTTPParamVector + HTTPRegionRanker",
                 "投影 100 维固定白盒概念：攻击原语、\n良性抑制器、解码深度与同级参数竞争"),
                ("双向白盒分类与上下文复核",
                 "HTTPMulti/Value · Prototypes+DeepV3+TreeV3",
                 "权衡攻击原语与良性抑制器，并结合\nHTTPResolution 上下文语法复核定性"),
            ],
            # Track 3: WHEN
            [
                ("覆盖度与预算缺陷监控",
                 "HTTPScanStats · HTTPScanIssue",
                 "记录抓包完整度、协议分块畸形、超限\n省略字段与 Top-K 截断 SelectionCapped"),
                ("原型分布外与歧义判定",
                 "ProtoSimilarity < OODMinSim · summarize()",
                 "基于原型余弦距离识别 OOD，汇总\n未知家族、语法受限与上下文歧义标志"),
            ],
        ]

        cross_up = "锁定致警字段/分段"
        cross_dn = "原型相似度与家族"

        out_hdr = "DetectionResult（脱离缓冲区）"
        out_verdict = "Alert · Review · Family · RiskScore (RiskSource)"
        out_t1_t = "WHERE · DetectionEvidence"
        out_t1_b = "[Start, End) · Chain · Localized\nDetectionField（位置 / 角色 / 解码层数）"
        out_t2_t = "WHY · TopDrivers 与反事实验证"
        out_t2_b = "DimExplanation（攻击原语 vs. 良性抑制器）\n诊断路径 ExplainPayloadEvidence2x 抹除验证"
        out_t3_t = "WHEN · 覆盖度与 Recommend()"
        out_t3_b = "DetectionCoverage · 7位 Uncertainty 掩码\nRecommend(policy) → Alert / Review / Block"
        cf_badge = "反事实抹除闭环"

    # =========================================================================
    # 1. Clean, Spacious Coordinate System
    # =========================================================================
    in_x, in_w = 0.16, 2.40
    lane_hdr_x, lane_hdr_w = 2.80, 0.90

    col_w = 3.40
    col_gap = 0.42
    col_xs = [3.88, 3.88 + col_w + col_gap]   # 3.88..7.28, 7.70..11.10
    out_x, out_w = 11.54, 3.30                # 11.54..14.84

    lane_h = 1.48
    lane_gap = 0.36
    lane_ys = [
        0.34 + 2 * (lane_h + lane_gap),       # 4.02 .. 5.50
        0.34 + 1 * (lane_h + lane_gap),       # 2.18 .. 3.66
        0.34,                                 # 0.34 .. 1.82
    ]
    card_pad_y = 0.08
    card_h = lane_h - 2 * card_pad_y          # 1.32

    spine_y, spine_h = 5.96, 0.56
    ws_x0 = 3.74
    ws_x1 = col_xs[1] + col_w + 0.14          # 11.24
    ws_y0 = 0.22
    ws_y1 = 5.76

    # =========================================================================
    # 2. Title & Subtitle
    # =========================================================================
    draw_text(ax, W / 2.0, 6.90, main_title, fontsize=12.0 if not is_zh else 12.6,
              color=C_NAVY, bold=True, lang=lang)
    draw_text(ax, W / 2.0, 6.64, sub_title, fontsize=7.6 if not is_zh else 7.9,
              color=C_SLATE, bold=False, lang=lang)

    # =========================================================================
    # 3. Top 3-Stage Serial Backbone Header
    # =========================================================================
    # Left entry banner
    add_rbox(ax, in_x, spine_y, lane_hdr_x + lane_hdr_w - in_x, spine_h,
             fc="#EDF2F7", ec="#A0AEC0", lw=0.85, r=0.11, z=3)
    draw_text(ax, (in_x + lane_hdr_x + lane_hdr_w) / 2.0, spine_y + 0.36,
              "Core API Entry & Tracks" if not is_zh else "核心入口与并行三轨",
              fontsize=7.8 if not is_zh else 8.1, color=C_NAVY, bold=True, lang=lang, z=4)
    draw_text(ax, (in_x + lane_hdr_x + lane_hdr_w) / 2.0, spine_y + 0.15,
              "github.com/yaklang/secvec" if not is_zh else "github.com/yaklang/secvec",
              fontsize=6.4, color=C_SLATE, mono=True, lang="en", z=4)

    stage_boxes = [(col_xs[0], col_w), (col_xs[1], col_w), (out_x, out_w)]
    spine_cols = ["#23395D", "#2C5E7A", C_OUT]
    add_arrow(ax, (lane_hdr_x + lane_hdr_w + 0.03, spine_y + spine_h / 2.0),
              (col_xs[0] - 0.03, spine_y + spine_h / 2.0), color=C_NAVY, lw=1.7, ms=12, z=5)

    for i, ((sx, sw), (stag, sname, ssub)) in enumerate(zip(stage_boxes, stages)):
        fc = spine_cols[i]
        add_rbox(ax, sx, spine_y, sw, spine_h, fc=fc, ec="#1A202C", lw=0.85, r=0.11, z=3)
        bw = 0.36 if not is_zh else 0.62
        add_rbox(ax, sx + 0.08, spine_y + 0.11, bw, 0.34, fc="#FFFFFF", ec="none", r=0.07, alpha=0.95, z=3.5)
        draw_text(ax, sx + 0.08 + bw / 2.0, spine_y + 0.28, stag,
                  fontsize=7.4 if not is_zh else 6.8, color=fc, bold=True, lang=lang, z=4.0)
        tx = sx + 0.14 + bw + (sw - bw - 0.22) / 2.0
        draw_text(ax, tx, spine_y + 0.38, sname,
                  fontsize=7.9 if not is_zh else 8.1, color="#FFFFFF", bold=True, lang=lang, z=4.0)
        draw_text(ax, tx, spine_y + 0.15, ssub,
                  fontsize=5.85 if not is_zh else 5.8, color="#DCE7F3", mono=True, lang="en", z=4.0)
        if i < 2:
            nx = stage_boxes[i + 1][0]
            add_arrow(ax, (sx + sw + 0.03, spine_y + spine_h / 2.0),
                      (nx - 0.03, spine_y + spine_h / 2.0), color=C_NAVY, lw=1.8, ms=13, z=5)

    # =========================================================================
    # 4. Shared Single-Pass Workspace Frame
    # =========================================================================
    add_rbox(ax, ws_x0, ws_y0, ws_x1 - ws_x0, ws_y1 - ws_y0,
             fc=C_BG_WS, ec="#718096", lw=1.05, r=0.15, ls="--", z=0.5)
    ws_cap_w = 7.05 if not is_zh else 6.95
    add_rbox(ax, (ws_x0 + ws_x1) / 2.0 - ws_cap_w / 2.0, ws_y1 - 0.14, ws_cap_w, 0.27,
             fc="#EDF2F7", ec="#718096", lw=0.8, r=0.09, z=4.0)
    draw_text(ax, (ws_x0 + ws_x1) / 2.0, ws_y1 - 0.005, ws_label,
              fontsize=6.8 if not is_zh else 7.0, color=C_NAVY, bold=True, lang=lang, z=4.5)

    # =========================================================================
    # 5. Dual Real Code Entrypoints on Left (HTTP + Payload -> Shared Bus)
    # =========================================================================
    def draw_entry_box(y0, h, hdr, api, sub, accent):
        add_rbox(ax, in_x + 0.04, y0 - 0.04, in_w, h, fc="#CBD5E0", ec="none", r=0.12, alpha=0.4, z=2.5)
        add_rbox(ax, in_x, y0, in_w, h, fc="#FFFFFF", ec=accent, lw=1.3, r=0.12, z=3.0)
        add_rbox(ax, in_x + 0.02, y0 + h - 0.34, in_w - 0.04, 0.32, fc=accent, ec="none", r=0.08, z=3.5)
        draw_text(ax, in_x + in_w / 2.0, y0 + h - 0.18, hdr,
                  fontsize=7.6 if not is_zh else 7.8, color="#FFFFFF", bold=True, lang=lang, z=4.0)
        add_rbox(ax, in_x + 0.08, y0 + 0.44, in_w - 0.16, 0.28, fc="#F1F5F9", ec="#CBD5E0", lw=0.65, r=0.06, z=3.8)
        draw_text(ax, in_x + in_w / 2.0, y0 + 0.58, api,
                  fontsize=6.25, color=accent, bold=True, mono=True, lang="en", z=4.2)
        draw_text(ax, in_x + in_w / 2.0, y0 + 0.21, sub,
                  fontsize=6.4 if not is_zh else 6.5, color=C_SLATE, lang=lang, z=4.2)

    ey_http, eh = 3.24, 1.18
    ey_pay = 1.48
    draw_entry_box(ey_http, eh, in_hdr_http, in_api_http, in_sub_http, "#1B2A4A")
    draw_entry_box(ey_pay, eh, in_hdr_pay, in_api_pay, in_sub_pay, "#2C5E7A")

    # Clean vertical fan-out bus connecting both entries to all 3 parallel tracks
    bus_x = in_x + in_w + 0.11
    ax.plot([in_x + in_w, bus_x], [ey_http + eh / 2.0, ey_http + eh / 2.0], color=C_NAVY, lw=1.55, zorder=4.5)
    ax.plot([in_x + in_w, bus_x], [ey_pay + eh / 2.0, ey_pay + eh / 2.0], color="#2C5E7A", lw=1.55, zorder=4.5)
    ax.plot([bus_x, bus_x], [lane_ys[2] + lane_h / 2.0, lane_ys[0] + lane_h / 2.0], color=C_NAVY, lw=1.6, zorder=4.5)
    for li, ly in enumerate(lane_ys):
        add_arrow(ax, (bus_x, ly + lane_h / 2.0), (lane_hdr_x - 0.03, ly + lane_h / 2.0),
                  color=lanes[li][2], lw=1.6, ms=11, z=5)

    # =========================================================================
    # 6. Three Parallel Horizontal Swimlanes (2 Core Columns inside Workspace)
    # =========================================================================
    for li, ((l_tag, l_sub, l_col, l_bg, l_hdr), ly) in enumerate(zip(lanes, lane_ys)):
        # Swimlane band
        add_rbox(ax, lane_hdr_x, ly, ws_x1 - lane_hdr_x - 0.06, lane_h,
                 fc=l_bg, ec=l_col, lw=0.8, r=0.13, alpha=0.88, z=1.2)
        # Left swimlane badge
        add_rbox(ax, lane_hdr_x, ly, lane_hdr_w, lane_h,
                 fc=l_col, ec=l_col, lw=0.9, r=0.13, z=2.2)
        draw_text(ax, lane_hdr_x + lane_hdr_w / 2.0, ly + lane_h * 0.67, l_tag,
                  fontsize=8.8, color="#FFFFFF", bold=True, lang="en", z=3)
        ax.plot([lane_hdr_x + 0.14, lane_hdr_x + lane_hdr_w - 0.14],
                [ly + lane_h * 0.46, ly + lane_h * 0.46],
                color="#FFFFFF", lw=0.75, alpha=0.55, zorder=3)
        draw_text(ax, lane_hdr_x + lane_hdr_w / 2.0, ly + lane_h * 0.23, l_sub,
                  fontsize=6.8 if not is_zh else 7.2, color="#EDF2F7", lang=lang, linespacing=1.22, z=3)

        # Two core cards (Stage 1 -> Stage 2)
        cy = ly + card_pad_y
        mid_y = ly + lane_h / 2.0
        for si in range(2):
            title, api, desc = cards[li][si]
            draw_core_card(ax, col_xs[si], cy, col_w, card_h, title, api, desc, l_col, l_hdr, lang=lang)
        add_arrow(ax, (col_xs[0] + col_w + 0.03, mid_y), (col_xs[1] - 0.03, mid_y),
                  color=l_col, lw=1.7, ms=12, z=5)

    # =========================================================================
    # 7. Cross-Track Coupling Arrows in Stage 2 (Clean Corridors!)
    # =========================================================================
    corridor_12_y = (lane_ys[1] + lane_h + lane_ys[0]) / 2.0
    corridor_23_y = (lane_ys[2] + lane_h + lane_ys[1]) / 2.0
    s2_ax = col_xs[1] + col_w * 0.34

    # Track 2 -> Track 1 (Winning target lock)
    add_arrow(ax, (s2_ax, lane_ys[1] + card_pad_y + card_h + 0.02),
              (s2_ax, lane_ys[0] + card_pad_y - 0.02), color=C_T2, lw=1.45, ls="--", ms=11, z=6)
    pw_u = 1.38 if not is_zh else 1.24
    add_rbox(ax, s2_ax + 0.10, corridor_12_y - 0.12, pw_u, 0.24,
             fc="#FFFFFF", ec=C_T2, lw=0.75, r=0.07, alpha=0.98, z=6.2)
    draw_text(ax, s2_ax + 0.10 + pw_u / 2.0, corridor_12_y, cross_up,
              fontsize=6.2 if not is_zh else 6.4, color=C_T2, bold=True, lang=lang, z=6.5)

    # Track 2 -> Track 3 (ProtoSimilarity & Family)
    add_arrow(ax, (s2_ax, lane_ys[1] + card_pad_y - 0.02),
              (s2_ax, lane_ys[2] + card_pad_y + card_h + 0.02), color=C_T3, lw=1.45, ls="--", ms=11, z=6)
    pw_d = 1.38 if not is_zh else 1.24
    add_rbox(ax, s2_ax + 0.10, corridor_23_y - 0.12, pw_d, 0.24,
             fc="#FFFFFF", ec=C_T3, lw=0.75, r=0.07, alpha=0.98, z=6.2)
    draw_text(ax, s2_ax + 0.10 + pw_d / 2.0, corridor_23_y, cross_dn,
              fontsize=6.2 if not is_zh else 6.4, color=C_T3, bold=True, lang=lang, z=6.5)

    # =========================================================================
    # 8. Stage 3 Right-Hand Unified Output Hub (1:1 Aligned with All 3 Tracks)
    # =========================================================================
    out_y0 = lane_ys[2] - 0.12       # 0.22
    out_y1 = 5.84                    # neatly below Stage 3 spine header (5.96)
    out_h = out_y1 - out_y0          # 5.62

    add_rbox(ax, out_x + 0.045, out_y0 - 0.045, out_w, out_h, fc="#CBD5E0", ec="none", r=0.14, alpha=0.45, z=2.0)
    add_rbox(ax, out_x, out_y0, out_w, out_h, fc=C_OUT_BG, ec=C_OUT, lw=1.45, r=0.14, z=2.5)

    # Verdict strip at top of Output Hub (y = 5.46 .. 5.80)
    # Compact single dark header + verdict line right above Layer 1 (Layer 1 top = 5.38)
    # Wait: lane_ys[0] mid = 4.76. If out_layer_h = 1.22, Layer 1 spans 4.15 .. 5.37!
    # That leaves 5.40 .. 5.82 (0.42 tall) for a crisp compact header+verdict strip!
    add_rbox(ax, out_x + 0.02, 5.44, out_w - 0.04, 0.38, fc=C_OUT, ec="none", r=0.10, z=3.0)
    draw_text(ax, out_x + out_w / 2.0, 5.69, out_hdr,
              fontsize=7.3 if not is_zh else 7.4, color="#FFFFFF", bold=True, lang=lang, z=3.8)
    draw_text(ax, out_x + out_w / 2.0, 5.515, out_verdict,
              fontsize=5.7, color="#DCE7F3", bold=False, mono=True, lang="en", z=3.8)

    out_layer_h = 1.20
    layer_specs = [
        (out_t1_t, out_t1_b, C_T1, C_T1_BG),
        (out_t2_t, out_t2_b, C_T2, C_T2_BG),
        (out_t3_t, out_t3_b, C_T3, C_T3_BG),
    ]
    layer_tops = []
    layer_bots = []
    for li, (lt, lb, lc, lfc) in enumerate(layer_specs):
        mid_y = lane_ys[li] + lane_h / 2.0
        ly_b = mid_y - out_layer_h / 2.0
        layer_bots.append(ly_b)
        layer_tops.append(ly_b + out_layer_h)

        add_rbox(ax, out_x + 0.11, ly_b, out_w - 0.22, out_layer_h,
                 fc=lfc, ec=lc, lw=1.15, r=0.10, z=3.2)
        add_rbox(ax, out_x + 0.11, ly_b, 0.09, out_layer_h, fc=lc, ec="none", r=0.04, z=3.5)

        cx_t = out_x + 0.22 + (out_w - 0.34) / 2.0
        draw_text(ax, cx_t, ly_b + out_layer_h - 0.24, lt,
                  fontsize=7.2 if not is_zh else 7.3, color=lc, bold=True, lang=lang, z=4.0)
        draw_text(ax, cx_t, ly_b + (out_layer_h - 0.38) / 2.0 + 0.02, lb,
                  fontsize=6.2 if not is_zh else 6.3, color="#24303F", lang=lang,
                  linespacing=1.38 if is_zh else 1.32, z=4.0)

        # Crisp straight horizontal arrow Stage 2 -> aligned Output Layer
        add_arrow(ax, (col_xs[1] + col_w + 0.03, mid_y), (out_x + 0.07, mid_y),
                  color=lc, lw=1.75, ms=12, z=5.5)

    # Optional Counterfactual Span-Ablation connector between Layer 1 (Evidence) & Layer 2 (Why)
    cf_x = out_x + 0.48
    add_arrow(ax, (cf_x, layer_bots[0] - 0.01), (cf_x, layer_tops[1] + 0.01),
              color=C_TEAL, lw=1.5, ls="--", ms=10, z=6.0)
    cf_pw = 1.62 if not is_zh else 1.34
    cf_cy = (layer_bots[0] + layer_tops[1]) / 2.0
    add_rbox(ax, cf_x + 0.10, cf_cy - 0.125, cf_pw, 0.25,
             fc="#E8F8F5", ec=C_TEAL, lw=0.85, r=0.07, alpha=0.99, z=6.2)
    draw_text(ax, cf_x + 0.10 + cf_pw / 2.0, cf_cy, cf_badge,
              fontsize=6.1 if not is_zh else 6.3, color="#0E6251", bold=True, lang=lang, z=6.5)

    base = "fig_I0_secvec_core_pipeline" if not is_zh else "fig_I0_secvec_core_pipeline_zh"
    p_pdf = os.path.join(FIG_DIR, f"{base}.pdf")
    p_png = os.path.join(FIG_DIR, f"{base}.png")
    fig.savefig(p_pdf, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(p_png, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  [Saved] {p_pdf}")
    print(f"  [Saved] {p_png}")


if __name__ == "__main__":
    print("Generating concise code-faithful SecVec Core Three-Track Flowcharts (EN + ZH)...")
    build_core_flowchart("en")
    build_core_flowchart("zh")
    print("Done.")
