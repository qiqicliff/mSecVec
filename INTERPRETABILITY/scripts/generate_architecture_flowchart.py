#!/usr/bin/env python3
"""
Generate publication-grade vector flowcharts (.pdf + .png) illustrating
SecVec v0.3.8 Single-Pass Co-Emission Three-Track Architecture
(Serial Single-Pass Execution Spine x 3 Parallel Logical Tracks: WHERE / WHY / WHEN).

Produces:
  - figures/fig_I0_single_pass_three_track.{pdf,png}     (English IEEEtran version)
  - figures/fig_I0_single_pass_three_track_zh.{pdf,png}  (Chinese Noto Sans SC version)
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

# Register local Noto Sans SC fonts for razor-sharp Chinese rendering
NOTO_REG_PATH = "/root/.local/share/fonts/NotoSansSC-Regular.ttf"
NOTO_BOLD_PATH = "/root/.local/share/fonts/NotoSansSC-Bold.ttf"
for fp in (NOTO_REG_PATH, NOTO_BOLD_PATH):
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)

FP_ZH_REG = fm.FontProperties(fname=NOTO_REG_PATH) if os.path.exists(NOTO_REG_PATH) else fm.FontProperties(family="Droid Sans Fallback")
FP_ZH_BOLD = fm.FontProperties(fname=NOTO_BOLD_PATH) if os.path.exists(NOTO_BOLD_PATH) else FP_ZH_REG

# Cohesive palette matching fig_I1..I6
C_NAVY      = "#1B2A4A"
C_SLATE_DK  = "#2D3748"
C_SLATE     = "#4A5568"
C_BG_WS     = "#F8FAFC"

# Track 1: WHERE (Ocean Blue)
C_T1        = "#1F618D"
C_T1_BG     = "#EEF5FB"
C_T1_HDR    = "#D6E8F7"

# Track 2: WHY (Crimson + Teal causal accent)
C_T2        = "#B03A2E"
C_T2_BG     = "#FDF3F2"
C_T2_HDR    = "#FADBD8"
C_TEAL      = "#117A65"

# Track 3: WHEN (Amber / Ochre)
C_T3        = "#B9770E"
C_T3_BG     = "#FEF9EC"
C_T3_HDR    = "#FDEBD0"

# Output Hub (Deep Slate / Indigo)
C_OUT       = "#243447"
C_OUT_BG    = "#F4F6F9"


def add_rbox(ax, x, y, w, h, fc, ec, lw=1.0, r=0.13, ls="-", alpha=1.0, z=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z
    )
    ax.add_patch(patch)
    return patch


def add_arrow(ax, p0, p1, color, lw=1.4, ls="-", rad=0.0, ms=11, z=5, alpha=0.95):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle=f"-|>,head_length={ms*0.42:.1f},head_width={ms*0.24:.1f}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, alpha=alpha, zorder=z
    )
    ax.add_patch(arr)
    return arr


def draw_text(ax, x, y, s, fontsize, color="#1A202C", ha="center", va="center",
              bold=False, mono=False, lang="en", linespacing=1.28, z=6):
    if lang == "zh" and not mono:
        fp = FP_ZH_BOLD if bold else FP_ZH_REG
        ax.text(x, y, s, fontsize=fontsize, color=color, ha=ha, va=va,
                fontproperties=fp, linespacing=linespacing, zorder=z)
    else:
        ax.text(x, y, s, fontsize=fontsize, color=color, ha=ha, va=va,
                fontweight="bold" if bold else "normal",
                family="DejaVu Sans Mono" if mono else "DejaVu Sans",
                linespacing=linespacing, zorder=z)


def draw_card(ax, x, y, w, h, title, body, accent, hdr_fc, lang="en", title_fs=7.1, body_fs=6.5):
    # Subtle drop shadow
    add_rbox(ax, x + 0.04, y - 0.04, w, h, fc="#CBD5E0", ec="none", lw=0, r=0.12, alpha=0.40, z=2.5)
    # Card body
    add_rbox(ax, x, y, w, h, fc="#FFFFFF", ec=accent, lw=1.05, r=0.12, z=3)
    # Top colored title header strip
    hdr_h = 0.42
    add_rbox(ax, x + 0.02, y + h - hdr_h - 0.015, w - 0.04, hdr_h, fc=hdr_fc, ec="none", lw=0, r=0.09, z=3.5)
    ax.plot([x + 0.03, x + w - 0.03], [y + h - hdr_h - 0.015, y + h - hdr_h - 0.015],
            color=accent, linewidth=0.65, alpha=0.55, zorder=3.8)
    # Title text
    draw_text(ax, x + w / 2.0, y + h - hdr_h / 2.0 - 0.01, title,
              fontsize=title_fs, color=accent, bold=True, lang=lang, z=4.5)
    # Body text
    body_cy = y + (h - hdr_h - 0.02) / 2.0
    draw_text(ax, x + w / 2.0, body_cy, body,
              fontsize=body_fs, color="#24303F", bold=False, lang=lang,
              linespacing=1.35 if lang == "zh" else 1.30, z=4.5)


def build_flowchart(lang="en"):
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Wider & slightly taller canvas for crisp, airy spacing and aligned output hub
    W, H = 16.2, 8.75
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    is_zh = (lang == "zh")

    # =========================================================================
    # Copy deck (100% grounded in SecVec v0.3.8 source code)
    # =========================================================================
    if not is_zh:
        main_title = "SecVec v0.3.8 Single-Pass Co-Emission Architecture: Serial Scanning Spine with Three Parallel Logical Tracks"
        sub_title = "One deterministic linear pass over raw bytes simultaneously updates decoupled WHERE, WHY, and WHEN state inside a reusable per-lane workspace (zero re-scan, zero backprop)"
        ws_label = "Shared Per-Lane Zero-Copy Workspace (HTTPRegionWorkspace)  —  Single Linear Pass over Raw Buffer"

        stages = [
            ("S1", "Input & Dissection", "Wire framing / syntax split"),
            ("S2", "Decode & Ragel FSM", "Bounded decode + minirehs"),
            ("S3", "White-Box Decision", "Model scoring + context"),
            ("S4", "Binding & Proof", "Assembly + span ablation"),
            ("S5", "Unified Emission", "Detached audit + reset"),
        ]

        lanes = [
            ("TRACK 1\nWHERE", "Location &\nForensics", C_T1, C_T1_BG, C_T1_HDR),
            ("TRACK 2\nWHY", "White-Box\nCausality", C_T2, C_T2_BG, C_T2_HDR),
            ("TRACK 3\nWHEN", "Coverage &\nAbstention", C_T3, C_T3_BG, C_T3_HDR),
        ]

        cards = [
            # Track 1: WHERE
            [
                ("Wire Cursor & Span Table",
                 "Records raw [Start, End) offsets\n(resultSpans), HTTP location,\ncomponent & container (0-copy)"),
                ("Chain Span & Inverse Map",
                 "Captures TrackRaw / TrackDecoded\noperator chain spans, decode\nlayers & NormRawRange remap"),
                ("Winning Target Locker",
                 "Binds strictly to the decisive\nfield index or segment causing\nAlert/Review (no rank guessing)"),
                ("Evidence Binder",
                 "Writes [Start, End), Chain, Field\n& Localized flag (honest field\nspan if no local chain match)"),
            ],
            # Track 2: WHY
            [
                ("Role & Context Initializer",
                 "Syntax-boundary segmentation;\ninitializes field Role, global\nstats & sibling peer slots"),
                ("128d White-Box Projector",
                 "100d fixed concepts: CWE prims,\nbenign suppressors, decode depth,\nsyntax balance & peer_risk_excess"),
                ("White-Box Classifier & Review",
                 "Payload: Prototypes + DCN/GBDT\nHTTP: Request + Value Forests +\ncontext syntax HTTPResolution"),
                ("Drivers & Causal Verifier",
                 "Ranks TopDrivers by x·align·w;\ndiagnostic path masks [Start,End)\nto prove ValueWithoutSpan drop"),
            ],
            # Track 3: WHEN
            [
                ("Capture & Framing Validator",
                 "Checks HTTPInputState, chunk/\nheader integrity & field/byte\nbudgets; flags HTTPScanIssue"),
                ("Budget, Top-K & Format",
                 "Tracks payload/decoded bytes,\nOmittedFields, SelectionCapped,\nsyntax cap & SerializedContent"),
                ("OOD & Ambiguity Detector",
                 "Evaluates ProtoSimilarity OOD,\nUnknownFamily & AmbiguousContext\n(multi-syntax / unstable decode)"),
                ("Uncertainty & Policy Router",
                 "Aggregates Coverage.Complete &\n7-bit Uncertainty; Recommend()\nforces REVIEW on any gap"),
            ],
        ]

        input_lbl = "Raw Wire Input\nHTTP Request or\nLong Document"
        cross_s3_up = "winning index"
        cross_s3_dn = "ProtoSim & family"
        cross_s4_cf = "Causal Loop: mask [Start, End)"

        out_hdr = "Detached Audit Object\nDetectionResult / PayloadEvidence"
        out_verdict = "Verdict: Alert · Family · Risk · Tier"
        out_t1 = "Layer 1 (WHERE)\n[Start, End) · Chain · Localized\nLocation · Component · Layers"
        out_t2 = "Layer 2 (WHY)\nTopDrivers (Attack & Suppressors)\nCWE / ATT&CK · ValueWithoutSpan"
        out_t3 = "Layer 3 (WHEN)\nCoverage.Complete · ScanIssues\n7-bit Uncertainty · ALLOW / REVIEW"
        reset_lbl = "Stage 5 In-Place Workspace Reset  (Zero Re-Scan  ·  0.0088 Go allocs/req  ·  162 µs P50 pure CPU  →  Next Request)"

    else:
        main_title = "SecVec v0.3.8 同源单遍扫描三轨输出架构流程图"
        sub_title = "时间维度单遍串行线性扫描，逻辑维度同步推进位置归因、白盒语义因果与边界审计三条并行轨道，全程复用独立工作区且零反向传播"
        ws_label = "每通道独立复用内存工作区（HTTPRegionWorkspace）  —  单遍顺序扫描 · 无二次回溯 · 零事后梯度"

        stages = [
            ("阶段一", "输入校验与协议拆解", "报文边界与语法分段"),
            ("阶段二", "有界解码与自动机扫描", "递归解码与 Ragel 状态机"),
            ("阶段三", "白盒空间裁决与复核", "模型判决与上下文验证"),
            ("阶段四", "三轨绑定与反事实核验", "证据装配与因果闭环"),
            ("阶段五", "三层结果统一发射", "独立输出与工作区重置"),
        ]

        lanes = [
            ("轨道一\nWHERE", "位置归因\n精确取证", C_T1, C_T1_BG, C_T1_HDR),
            ("轨道二\nWHY", "白盒语义\n因果解释", C_T2, C_T2_BG, C_T2_HDR),
            ("轨道三\nWHEN", "覆盖边界\n拒识审计", C_T3, C_T3_BG, C_T3_HDR),
        ]

        cards = [
            # Track 1: WHERE
            [
                ("报文游标与字段跨度表",
                 "零拷贝记录各字段与分段的\n原始字节起止偏移、协议区段\n及键值组件与嵌套容器层级"),
                ("操作链跨度与逆向映射器",
                 "捕获原始态与解码态攻击链\n匹配区间、递归解码层数并\n逆向映射回原始报文字节区间"),
                ("胜出归因目标锁定器",
                 "严格依据最终触发告警或复核\n的致警字段索引或分段编号\n锁定唯一目标，绝不盲猜排名"),
                ("精确证据绑定器",
                 "写入原始字节区间、操作链名\n与字段定位元数据；无局部链\n命中时如实保留完整字段范围"),
            ],
            # Track 2: WHY
            [
                ("分段与上下文角色初始化",
                 "按语法边界无截断切分长文档\n初始化字段语义角色、全局请求\n上下文槽位与同级统计结构"),
                ("128维白盒特征投影器",
                 "实时累加100维固定白盒坐标：\n攻击原语、良性抑制器、解码深度\n语法平衡与同级参数竞争差值"),
                ("白盒空间分类与上下文复核",
                 "载荷：多原型余弦与交叉提升树\n请求：池化森林与字段值森林\n加语法上下文复核权衡善恶"),
                ("驱动排序与反事实消融验证",
                 "按激活度、原型对齐与权重排\n序关键驱动；诊断路径抹除字节\n区间验证残余激活衰减归零"),
            ],
            # Track 3: WHEN
            [
                ("抓包契约与协议帧校验器",
                 "校验输入完整性声明、协议帧\n分块合法性及字段字节预算，\n发现截断或畸形立即置位缺陷"),
                ("预算、截断与格式监控器",
                 "累计扫描与解码字节数、超限\n省略字段数、候选集截断状态、\n语法上限与独立序列化格式标识"),
                ("原型分布外与歧义判定器",
                 "基于原型相似度评估分布外风险\n并检测攻击家族无法归属或\n多重语法上下文歧义状态"),
                ("不确定性掩码与策略路由器",
                 "收敛扫描完整度与七位不确定性\n位掩码，由策略路由器在存在\n盲区或歧义时强制转人工复核"),
            ],
        ]

        input_lbl = "原始流量输入\nHTTP 报文或\n任意长度载荷"
        cross_s3_up = "锁定致警字段"
        cross_s3_dn = "原型相似度与家族"
        cross_s4_cf = "因果闭环：抹除原始区间"

        out_hdr = "脱离缓冲区的独立审计结果\nDetectionResult / PayloadEvidence"
        out_verdict = "裁决结论：告警 · 攻击家族 · 风险分 · 分级"
        out_t1 = "第一层 · 位置证据（WHERE）\n原始字节起止区间 · 操作链名称\n所属协议区段 · 键值角色 · 解码层数"
        out_t2 = "第二层 · 语义与因果（WHY）\n正向攻击原语与负向良性抑制驱动\nCWE与ATT&CK映射 · 反事实残余证明"
        out_t3 = "第三层 · 覆盖与边界（WHEN）\n扫描完整度统计 · 协议与预算缺陷\n七位不确定性掩码 · 放行 / 告警 / 复核"
        reset_lbl = "阶段五 · 原地清空复用工作区（零二次扫描 · 单请求 0.0088 次堆分配 · 纯 CPU 中位延迟 162 微秒 → 处理下一条流量）"

    # =========================================================================
    # 1. Horizontal & Vertical Geometry (Generous padding + 1:1 Output Hub)
    # =========================================================================
    in_x, in_w = 0.14, 1.18
    lane_hdr_x, lane_hdr_w = 1.48, 0.96

    col_w = 2.34
    col_gap = 0.28
    col_xs = [2.62 + i * (col_w + col_gap) for i in range(4)]  # ends at 12.82
    out_x, out_w = 13.24, 2.82  # ends at 16.06

    lane_h = 1.56
    lane_gap = 0.38
    lane_ys = [
        0.96 + 2 * (lane_h + lane_gap),  # 4.84 .. 6.40
        0.96 + 1 * (lane_h + lane_gap),  # 2.90 .. 4.46
        0.96,                             # 0.96 .. 2.52
    ]
    card_pad_y = 0.09
    card_h = lane_h - 2 * card_pad_y  # 1.38

    spine_y, spine_h = 7.30, 0.62

    ws_x0 = 2.50
    ws_x1 = col_xs[3] + col_w + 0.12
    ws_y0 = 0.80
    ws_y1 = 6.72
    ws_cap_w = 7.6 if not is_zh else 7.0

    stage_boxes = [
        (col_xs[0], col_w),
        (col_xs[1], col_w),
        (col_xs[2], col_w),
        (col_xs[3], col_w),
        (out_x, out_w),
    ]
    spine_colors = ["#23395D", "#284B63", "#2C5E7A", "#2F6690", C_OUT]

    in_y0 = lane_ys[1] + 0.02
    in_h = 1.52
    bus_x = in_x + in_w + 0.07
    in_mid_y = in_y0 + in_h / 2.0

    corridor_12_y = (lane_ys[1] + lane_h + lane_ys[0]) / 2.0
    corridor_23_y = (lane_ys[2] + lane_h + lane_ys[1]) / 2.0
    s3_ax = col_xs[2] + col_w * 0.34
    s4_ax = col_xs[3] + (col_w * 0.13 if not is_zh else col_w * 0.22)
    pw1 = 1.00 if not is_zh else 0.96
    pw2 = 1.24 if not is_zh else 1.22
    pw3 = 1.92 if not is_zh else 1.56

    out_y0 = lane_ys[2] - 0.04
    out_y1 = 7.16
    out_h = out_y1 - out_y0

    # =========================================================================
    # 2. Title & Subtitle
    # =========================================================================
    draw_text(ax, W / 2.0, 8.49, main_title, fontsize=11.8 if not is_zh else 12.6,
              color=C_NAVY, bold=True, lang=lang)
    draw_text(ax, W / 2.0, 8.18, sub_title, fontsize=7.6 if not is_zh else 8.0,
              color=C_SLATE, bold=False, lang=lang)

    # 2. Workspace dashed outer frame
    add_rbox(ax, ws_x0, ws_y0, ws_x1 - ws_x0, ws_y1 - ws_y0,
             fc=C_BG_WS, ec="#718096", lw=1.05, r=0.16, ls="--", z=0.5)
    add_rbox(ax, (ws_x0 + ws_x1) / 2.0 - ws_cap_w / 2.0, ws_y1 - 0.16, ws_cap_w, 0.30,
             fc="#EDF2F7", ec="#718096", lw=0.85, r=0.10, z=4.0)
    draw_text(ax, (ws_x0 + ws_x1) / 2.0, ws_y1 - 0.01, ws_label,
              fontsize=7.0 if not is_zh else 7.3, color=C_NAVY, bold=True, lang=lang, z=4.5)

    # 3. Top Serial Single-Pass Execution Spine
    for i, ((sx, sw), (s_tag, s_name, s_sub)) in enumerate(zip(stage_boxes, stages)):
        fc = spine_colors[i]
        add_rbox(ax, sx, spine_y, sw, spine_h, fc=fc, ec="#1A202C", lw=0.8, r=0.12, z=3)
        bw = 0.42 if not is_zh else 0.56
        add_rbox(ax, sx + 0.08, spine_y + 0.13, bw, 0.36, fc="#FFFFFF", ec="none", lw=0, r=0.08, alpha=0.95, z=3.5)
        draw_text(ax, sx + 0.08 + bw / 2.0, spine_y + 0.31, s_tag,
                  fontsize=6.9 if not is_zh else 6.5, color=fc, bold=True, lang=lang, z=4.0)
        tx = sx + 0.13 + bw + (sw - bw - 0.21) / 2.0
        draw_text(ax, tx, spine_y + 0.42, s_name,
                  fontsize=7.3 if not is_zh else 7.7, color="#FFFFFF", bold=True, lang=lang, z=4.0)
        draw_text(ax, tx, spine_y + 0.17, s_sub,
                  fontsize=6.2 if not is_zh else 6.4, color="#DCE7F3", bold=False, lang=lang, z=4.0)
        if i < 4:
            nx = stage_boxes[i + 1][0]
            add_arrow(ax, (sx + sw + 0.02, spine_y + spine_h / 2.0),
                      (nx - 0.02, spine_y + spine_h / 2.0),
                      color=C_NAVY, lw=1.8, ms=13, z=5)

    add_rbox(ax, in_x, spine_y, lane_hdr_x + lane_hdr_w - in_x, spine_h,
             fc="#EDF2F7", ec="#A0AEC0", lw=0.85, r=0.12, z=3)
    draw_text(ax, (in_x + lane_hdr_x + lane_hdr_w) / 2.0, spine_y + 0.41,
              "Serial Execution Spine" if not is_zh else "串行单遍主线",
              fontsize=7.7 if not is_zh else 8.1, color=C_NAVY, bold=True, lang=lang, z=4)
    draw_text(ax, (in_x + lane_hdr_x + lane_hdr_w) / 2.0, spine_y + 0.17,
              "Time Axis (5 Stages →)" if not is_zh else "时间顺序（五阶段推进 →）",
              fontsize=6.5 if not is_zh else 6.6, color=C_SLATE, bold=False, lang=lang, z=4)
    add_arrow(ax, (lane_hdr_x + lane_hdr_w + 0.02, spine_y + spine_h / 2.0),
              (col_xs[0] - 0.02, spine_y + spine_h / 2.0), color=C_NAVY, lw=1.6, ms=12, z=5)

    # 4. Three Parallel Horizontal Swimlanes
    for cx in col_xs:
        ax.plot([cx + col_w / 2.0, cx + col_w / 2.0], [lane_ys[2] - 0.06, spine_y - 0.02],
                color="#CBD5E0", linewidth=0.65, linestyle=":", zorder=0.8)

    for li, ((l_tag, l_sub, l_col, l_bg, l_hdr), ly) in enumerate(zip(lanes, lane_ys)):
        add_rbox(ax, lane_hdr_x, ly, ws_x1 - lane_hdr_x - 0.06, lane_h,
                 fc=l_bg, ec=l_col, lw=0.75, r=0.13, alpha=0.88, z=1.2)
        add_rbox(ax, lane_hdr_x, ly, lane_hdr_w, lane_h,
                 fc=l_col, ec=l_col, lw=0.9, r=0.13, z=2.2)
        draw_text(ax, lane_hdr_x + lane_hdr_w / 2.0, ly + lane_h * 0.66, l_tag,
                  fontsize=8.1 if not is_zh else 8.4, color="#FFFFFF", bold=True, lang=lang, linespacing=1.18, z=3)
        ax.plot([lane_hdr_x + 0.14, lane_hdr_x + lane_hdr_w - 0.14],
                [ly + lane_h * 0.43, ly + lane_h * 0.43],
                color="#FFFFFF", linewidth=0.7, alpha=0.55, zorder=3)
        draw_text(ax, lane_hdr_x + lane_hdr_w / 2.0, ly + lane_h * 0.22, l_sub,
                  fontsize=6.5 if not is_zh else 6.8, color="#EDF2F7", bold=False, lang=lang, linespacing=1.22, z=3)

        cy = ly + card_pad_y
        mid_y = ly + lane_h / 2.0
        for si in range(4):
            title, body = cards[li][si]
            draw_card(
                ax, col_xs[si], cy, col_w, card_h,
                title=title, body=body, accent=l_col, hdr_fc=l_hdr,
                lang=lang,
                title_fs=7.0 if not is_zh else 7.5,
                body_fs=6.4 if not is_zh else 6.6,
            )
            if si < 3:
                add_arrow(
                    ax,
                    (col_xs[si] + col_w + 0.02, mid_y),
                    (col_xs[si + 1] - 0.02, mid_y),
                    color=l_col, lw=1.45, ms=11, z=5
                )

    # 5. Left Raw Input Block
    add_rbox(ax, in_x, in_y0, in_w, in_h, fc="#FFFFFF", ec=C_NAVY, lw=1.35, r=0.13, z=3)
    add_rbox(ax, in_x + 0.02, in_y0 + in_h - 0.36, in_w - 0.04, 0.34, fc=C_NAVY, ec="none", r=0.09, z=3.5)
    draw_text(ax, in_x + in_w / 2.0, in_y0 + in_h - 0.19,
              "INPUT" if not is_zh else "输入流",
              fontsize=7.3, color="#FFFFFF", bold=True, lang=lang, z=4)
    draw_text(ax, in_x + in_w / 2.0, in_y0 + (in_h - 0.36) / 2.0, input_lbl,
              fontsize=6.55 if not is_zh else 7.0, color=C_NAVY, bold=True, lang=lang, linespacing=1.34, z=4)

    ax.plot([in_x + in_w, bus_x], [in_mid_y, in_mid_y], color=C_NAVY, lw=1.5, zorder=4.5)
    ax.plot([bus_x, bus_x], [lane_ys[2] + lane_h / 2.0, lane_ys[0] + lane_h / 2.0], color=C_NAVY, lw=1.5, zorder=4.5)
    for li, ly in enumerate(lane_ys):
        add_arrow(ax, (bus_x, ly + lane_h / 2.0), (lane_hdr_x - 0.02, ly + lane_h / 2.0),
                  color=lanes[li][2], lw=1.5, ms=10, z=5)

    # 6. Cross-Track Coupling Arrows (Centered cleanly in 0.38-tall corridors)
    add_arrow(ax, (s3_ax, lane_ys[1] + card_pad_y + card_h + 0.02),
              (s3_ax, lane_ys[0] + card_pad_y - 0.02), color=C_T2, lw=1.4, ls="--", ms=10, z=6)
    add_rbox(ax, s3_ax + 0.08, corridor_12_y - 0.125, pw1, 0.25,
             fc="#FFFFFF", ec=C_T2, lw=0.75, r=0.07, alpha=0.98, z=6.2)
    draw_text(ax, s3_ax + 0.08 + pw1 / 2.0, corridor_12_y,
              cross_s3_up, fontsize=5.9 if not is_zh else 6.1, color=C_T2, bold=True, lang=lang, z=6.5)

    add_arrow(ax, (s3_ax, lane_ys[1] + card_pad_y - 0.02),
              (s3_ax, lane_ys[2] + card_pad_y + card_h + 0.02), color=C_T3, lw=1.4, ls="--", ms=10, z=6)
    add_rbox(ax, s3_ax + 0.08, corridor_23_y - 0.125, pw2, 0.25,
             fc="#FFFFFF", ec=C_T3, lw=0.75, r=0.07, alpha=0.98, z=6.2)
    draw_text(ax, s3_ax + 0.08 + pw2 / 2.0, corridor_23_y,
              cross_s3_dn, fontsize=5.9 if not is_zh else 6.1, color=C_T3, bold=True, lang=lang, z=6.5)

    add_arrow(ax, (s4_ax, lane_ys[0] + card_pad_y - 0.02),
              (s4_ax, lane_ys[1] + card_pad_y + card_h + 0.02), color=C_TEAL, lw=1.55, ls="--", ms=11, z=6)
    add_rbox(ax, s4_ax + 0.08, corridor_12_y - 0.125, pw3, 0.25,
             fc="#E8F8F5", ec=C_TEAL, lw=0.85, r=0.07, alpha=0.99, z=6.2)
    draw_text(ax, s4_ax + 0.08 + pw3 / 2.0, corridor_12_y,
              cross_s4_cf, fontsize=5.85 if not is_zh else 6.1, color="#0E6251", bold=True, lang=lang, z=6.5)

    # 7. Stage 5 Right-Hand Unified Output Hub (1:1 Horizontal Alignment with Tracks 1/2/3!)
    add_rbox(ax, out_x + 0.045, out_y0 - 0.045, out_w, out_h, fc="#CBD5E0", ec="none", r=0.15, alpha=0.45, z=2.0)
    add_rbox(ax, out_x, out_y0, out_w, out_h, fc=C_OUT_BG, ec=C_OUT, lw=1.45, r=0.15, z=2.5)

    # Output Hub header (y = 6.66 .. 7.14)
    oh_h = 0.48
    add_rbox(ax, out_x + 0.02, out_y1 - oh_h - 0.02, out_w - 0.04, oh_h, fc=C_OUT, ec="none", r=0.11, z=3.0)
    draw_text(ax, out_x + out_w / 2.0, out_y1 - oh_h / 2.0 - 0.02, out_hdr,
              fontsize=6.9 if not is_zh else 7.1, color="#FFFFFF", bold=True, lang=lang, linespacing=1.24, z=3.8)

    # Unified Verdict banner (y = 6.32 .. 6.60)
    vb_y, vb_h = 6.32, 0.28
    add_rbox(ax, out_x + 0.10, vb_y, out_w - 0.20, vb_h, fc="#E2E8F0", ec=C_NAVY, lw=0.85, r=0.07, z=3.2)
    draw_text(ax, out_x + out_w / 2.0, vb_y + vb_h / 2.0, out_verdict,
              fontsize=6.35 if not is_zh else 6.25, color=C_NAVY, bold=True, lang=lang, z=3.8)

    # Three output strips centered at the EXACT midpoint of Track 1/2/3!
    out_layer_h = 1.24
    layer_data = [
        (out_t1, C_T1, C_T1_BG),
        (out_t2, C_T2, C_T2_BG),
        (out_t3, C_T3, C_T3_BG),
    ]
    for li, (ltxt, lc, lfc) in enumerate(layer_data):
        mid_y = lane_ys[li] + lane_h / 2.0
        ly_box = mid_y - out_layer_h / 2.0
        add_rbox(ax, out_x + 0.10, ly_box, out_w - 0.20, out_layer_h,
                 fc=lfc, ec=lc, lw=1.1, r=0.10, z=3.2)
        add_rbox(ax, out_x + 0.10, ly_box, 0.09, out_layer_h, fc=lc, ec="none", r=0.04, z=3.5)
        lines = ltxt.split("\n")
        cx_txt = out_x + 0.22 + (out_w - 0.32) / 2.0
        draw_text(ax, cx_txt, ly_box + out_layer_h - 0.26, lines[0],
                  fontsize=7.0 if not is_zh else 7.2, color=lc, bold=True, lang=lang, z=4.0)
        draw_text(ax, cx_txt, ly_box + (out_layer_h - 0.42) / 2.0 + 0.04,
                  "\n".join(lines[1:]),
                  fontsize=6.15 if not is_zh else 6.3, color="#24303F", bold=False, lang=lang,
                  linespacing=1.38 if is_zh else 1.32, z=4.0)

        # 100% horizontal straight arrow from S4 card directly into aligned Layer box!
        add_arrow(
            ax,
            (col_xs[3] + col_w + 0.02, mid_y),
            (out_x + 0.06, mid_y),
            color=lc, lw=1.7, rad=0.0, ms=12, z=5.5
        )

    # 8. Bottom Return Loop: In-Place Workspace Reset (Stage 5 -> Stage 1)
    ret_y = 0.34
    start_x = out_x + out_w / 2.0
    end_x = col_xs[0] + col_w / 2.0
    ax.plot([start_x, start_x], [out_y0 - 0.02, ret_y], color=C_SLATE, lw=1.35, ls="-", zorder=4)
    ax.plot([start_x, end_x], [ret_y, ret_y], color=C_SLATE, lw=1.35, ls="-", zorder=4)
    add_arrow(ax, (end_x, ret_y), (end_x, ws_y0 - 0.01), color=C_SLATE, lw=1.35, ms=11, z=4.5)

    pill_w = 9.5 if not is_zh else 9.0
    pill_cx = (start_x + end_x) / 2.0
    add_rbox(ax, pill_cx - pill_w / 2.0, ret_y - 0.16, pill_w, 0.32,
             fc="#FFFFFF", ec="#718096", lw=0.9, r=0.12, z=5)
    draw_text(ax, pill_cx, ret_y, reset_lbl,
              fontsize=6.95 if not is_zh else 7.15, color=C_SLATE_DK, bold=True, lang=lang, z=5.5)

    # Save PDF + 300-DPI PNG
    base = "fig_I0_single_pass_three_track" if not is_zh else "fig_I0_single_pass_three_track_zh"
    p_pdf = os.path.join(FIG_DIR, f"{base}.pdf")
    p_png = os.path.join(FIG_DIR, f"{base}.png")
    fig.savefig(p_pdf, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(p_png, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"  [Saved] {p_pdf}")
    print(f"  [Saved] {p_png}")


if __name__ == "__main__":
    print("Generating polished Single-Pass Co-Emission Three-Track Flowcharts (EN + ZH)...")
    build_flowchart("en")
    build_flowchart("zh")
    print("Done.")
