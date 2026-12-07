"""Master script to render all 6 four-quadrant comparison charts for The Fool:
- Rarity change WITHOUT effect change -> Nerf (MOTIF) / Buff (EXPLOSIVE_ARROWS)
- Rarity change WITH effect/stat rework -> Reworked (RAPID_SHOT, QUIVER, HEAVY_SHOT, ARCHERY)
- Zero-overlap labels on ALL Nerfed, Buffed, and Reworked cards.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
SUMM_PATH = ROOT / "outputs" / "causal-v2-expanded-2phase" / "all_cards_summary.csv"
OOF_PATH = ROOT / "outputs" / "causal-v2-expanded-2phase" / "nuisance_oof.parquet"
M0_PATH = ROOT / "data" / "reference" / "metrics-v0.113.0.json"
M1_PATH = ROOT / "data" / "reference" / "metrics-v0.113.1.json"

OUT_DIR_1 = ROOT / "outputs" / "causal-v2-expanded-2phase"
OUT_DIR_2 = ROOT / "docs" / "figures"

# 1. Pure Nerfs (13 official Nerfed + Mythic Form Ethereal nerf + Melodic Shot upgrade cost nerf + Motif pure rarity up Uncommon->Rare)
NERFED_114 = {
    "WAH_CHO_KI", "WAH_SYMPHONY", "BOUNCE", "LULLABY", "MYTHIC_FORM",
    "REPEAT_SHOT", "WAH_HAMMER", "CHO_FIRM", "CHO_READY", "KI_REST",
    "SONG_PATH", "VITRIOL", "VIOLENT_CHORD", "KI_VERSE",
    "MELODIC_SHOT", "MOTIF",
}

# 2. Pure Buffs (11 official Buffed, including Explosive Arrows Rare->Uncommon + pure dmg buff)
BUFFED_114 = {
    "SHOW_OFF", "UPROOT", "EXPLOSIVE_ARROWS", "ALL_IS_WELL", "CHO_CHORUS",
    "SORROWFUL_STRIKE", "QUIETUS", "SERRATED_ARROWS", "HONING", "PUNCH_OF_JOY", "JEST",
}

# 3. Reworked (effect changed, including cards that changed BOTH rarity and effect/scaling)
REWORKED_114 = {
    "GROWTH", "ARROW_STAB", "FLORESCENCE", "TUNE",
    "RECALL", "TRICK_SHOT", "HARMONIC_SHIELD", "WAH_KI",
    "RAPID_SHOT", "QUIVER", "HEAVY_SHOT", "ARCHERY", "SIMPLETON",
}


def status_of(cid):
    if cid in NERFED_114:
        return "nerf"
    if cid in BUFFED_114:
        return "buff"
    if cid in REWORKED_114:
        return "rework"
    return "unchanged"


def optimize_labels(labeled, all_pts, xlim, ylim, x_split, y_split, header_boxes, seed=42):
    """Vectorized repulsive label placement + hard non-overlap projection in [0, 100] x [0, 70] canvas units."""
    rng = np.random.default_rng(seed)
    xr = xlim[1] - xlim[0]
    yr = ylim[1] - ylim[0]
    W, H = 100.0, 70.0

    def to_u(x): return (x - xlim[0]) / xr * W
    def to_v(y): return (y - ylim[0]) / yr * H
    def from_u(u): return xlim[0] + u / W * xr
    def from_v(v): return ylim[0] + v / H * yr

    px = to_u(all_pts[:, 0])
    py = to_v(all_pts[:, 1])
    ax_u = to_u(labeled["x"].to_numpy())
    ax_v = to_v(labeled["y"].to_numpy())

    n = len(labeled)
    char_lens = np.array([max(len(str(s).replace(" ", "")), 2) for s in labeled["name_zhs"]], dtype=float)
    bw = 1.35 * char_lens + 1.35
    bh = np.full(n, 2.38)

    lu = ax_u.copy()
    lv = ax_v.copy()
    for i in range(n):
        du = 2.9 if labeled.loc[i, "x"] >= x_split else -2.9
        dv = 2.2 if labeled.loc[i, "y"] >= y_split else -2.2
        lu[i] += du + rng.uniform(-0.8, 0.8)
        lv[i] += dv + rng.uniform(-0.8, 0.8)

    req_u_mat = 0.5 * (bw[:, None] + bw[None, :]) + 0.35
    req_v_mat = 0.5 * (bh[:, None] + bh[None, :]) + 0.28
    ru_vec = (0.5 * bw + 0.75)[:, None]
    rv_vec = (0.5 * bh + 0.65)[:, None]

    # Phase 1: Vectorized annealed force-directed layout
    for step in range(900):
        temp = 0.28 * (1.0 - step / 900.0) + 0.025

        # Label-label repulsion
        du_ll = lu[:, None] - lu[None, :]
        dv_ll = lv[:, None] - lv[None, :]
        ou = req_u_mat - np.abs(du_ll)
        ov = req_v_mat - np.abs(dv_ll)
        overlap = (ou > 0) & (ov > 0)
        np.fill_diagonal(overlap, False)

        su = np.where(du_ll >= 0, 1.0, -1.0)
        sv = np.where(dv_ll >= 0, 1.0, -1.0)
        choose_u = (ou / req_u_mat) < (ov / req_v_mat)

        fu = np.sum(np.where(overlap & choose_u, su * ou * 0.80, 0.0), axis=1)
        fv = np.sum(np.where(overlap & (~choose_u), sv * ov * 0.95, 0.0), axis=1)

        # Label-point repulsion
        du_lp = lu[:, None] - px[None, :]
        dv_lp = lv[:, None] - py[None, :]
        mask_lp = (np.abs(du_lp) < ru_vec) & (np.abs(dv_lp) < rv_vec)
        ddu = np.where(np.abs(du_lp) > 0.06, du_lp, 0.12)
        ddv = np.where(np.abs(dv_lp) > 0.06, dv_lp, 0.12)
        dist2 = (ddu / ru_vec) ** 2 + (ddv / rv_vec) ** 2 + 0.08
        fu += np.sum(np.where(mask_lp, 0.34 * (ddu / ru_vec) / dist2, 0.0), axis=1)
        fv += np.sum(np.where(mask_lp, 0.34 * (ddv / rv_vec) / dist2, 0.0), axis=1)

        # Spring tether to own anchor
        du_a = lu - ax_u
        dv_a = lv - ax_v
        d_a = np.hypot(du_a, dv_a)
        fu += np.where(d_a > 7.5, -0.18 * du_a, np.where(d_a < 1.9, 0.28 * du_a / (d_a + 1e-4), 0.0))
        fv += np.where(d_a > 7.5, -0.18 * dv_a, np.where(d_a < 1.9, 0.28 * dv_a / (d_a + 1e-4), 0.0))

        lu += np.clip(fu, -2.2, 2.2) * temp
        lv += np.clip(fv, -2.0, 2.0) * temp

        lu = np.clip(lu, 0.5 * bw + 0.8, W - 0.5 * bw - 0.8)
        lv = np.clip(lv, 0.5 * bh + 0.8, H - 0.5 * bh - 0.8)
        for (u0, u1, v0, v1, push_v) in header_boxes:
            hit = ((u0 - 0.5 * bw) <= lu) & (lu <= (u1 + 0.5 * bw)) & ((v0 - 0.5 * bh) <= lv) & (lv <= (v1 + 0.5 * bh))
            lv = np.where(hit, push_v, lv)

    # Phase 2: Hard iterative overlap projection
    for _ in range(400):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                du = lu[i] - lu[j]
                dv = lv[i] - lv[j]
                req_u = 0.5 * (bw[i] + bw[j]) + 0.25
                req_v = 0.5 * (bh[i] + bh[j]) + 0.20
                ou = req_u - abs(du)
                ov = req_v - abs(dv)
                if ou > 0 and ov > 0:
                    moved = True
                    su = 1.0 if (du > 0 or (du == 0 and i < j)) else -1.0
                    sv = 1.0 if (dv > 0 or (dv == 0 and i < j)) else -1.0
                    if ou < ov:
                        lu[i] += 0.52 * su * ou
                        lu[j] -= 0.52 * su * ou
                    else:
                        lv[i] += 0.52 * sv * ov
                        lv[j] -= 0.52 * sv * ov
        lu = np.clip(lu, 0.5 * bw + 0.7, W - 0.5 * bw - 0.7)
        lv = np.clip(lv, 0.5 * bh + 0.7, H - 0.5 * bh - 0.7)
        for (u0, u1, v0, v1, push_v) in header_boxes:
            hit = ((u0 - 0.5 * bw) <= lu) & (lu <= (u1 + 0.5 * bw)) & ((v0 - 0.5 * bh) <= lv) & (lv <= (v1 + 0.5 * bh))
            if np.any(hit):
                lv = np.where(hit, push_v, lv)
                moved = True
        if not moved:
            break

    overlaps = 0
    for i in range(n):
        for j in range(i + 1, n):
            if abs(lu[i] - lu[j]) < 0.5 * (bw[i] + bw[j]) and abs(lv[i] - lv[j]) < 0.5 * (bh[i] + bh[j]):
                overlaps += 1

    return from_u(lu), from_v(lv), overlaps


def render_chart(
    df, x_col, y_col, x_split, y_split, xlim, ylim,
    title, xlabel, ylabel, q_titles, x_line_label, y_line_label,
    out_name, add_diag=False,
):
    fig, ax = plt.subplots(figsize=(17.2, 11.6), dpi=240)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFBFD")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    y_frac = (y_split - ylim[0]) / (ylim[1] - ylim[0])
    ax.axvspan(x_split, xlim[1], ymin=y_frac, ymax=1.0, color="#FFF5F5", alpha=0.55, zorder=0)
    ax.axvspan(xlim[0], x_split, ymin=y_frac, ymax=1.0, color="#FFFBEB", alpha=0.55, zorder=0)
    ax.axvspan(xlim[0], x_split, ymin=0.0, ymax=y_frac, color="#F0F9FF", alpha=0.60, zorder=0)
    ax.axvspan(x_split, xlim[1], ymin=0.0, ymax=y_frac, color="#F0FDF4", alpha=0.55, zorder=0)

    ax.grid(True, linestyle=":", linewidth=0.8, color="#CBD5E1", alpha=0.8, zorder=1)
    ax.axhline(y_split, color="#334155", linewidth=1.5, linestyle="--", alpha=0.85, zorder=2)
    ax.axvline(x_split, color="#334155", linewidth=1.5, linestyle="--", alpha=0.85, zorder=2)

    if add_diag:
        lo = max(xlim[0], ylim[0])
        hi = min(xlim[1], ylim[1])
        diag = np.linspace(lo, hi, 100)
        ax.plot(diag, diag, color="#94A3B8", linewidth=1.05, linestyle="-.", alpha=0.65, zorder=2)

    if y_line_label:
        ax.text(
            xlim[1] - (xlim[1] - xlim[0]) * 0.010,
            y_split + (ylim[1] - ylim[0]) * 0.010,
            y_line_label,
            ha="right", va="bottom", fontsize=9.2, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.88),
            zorder=6,
        )
    if x_line_label:
        ax.text(
            x_split + (xlim[1] - xlim[0]) * 0.007,
            ylim[0] + (ylim[1] - ylim[0]) * 0.015,
            x_line_label,
            ha="left", va="bottom", fontsize=9.2, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.88),
            zorder=6,
        )

    q_style = dict(boxstyle="round,pad=0.38", lw=1.0, alpha=0.92)
    pad_x = (xlim[1] - xlim[0]) * 0.014
    pad_y = (ylim[1] - ylim[0]) * 0.026
    ax.text(
        xlim[1] - pad_x, ylim[1] - pad_y, q_titles[0],
        ha="right", va="top", fontsize=10.8, fontweight="bold", color="#991B1B",
        bbox=dict(**q_style, facecolor="#FEE2E2", edgecolor="#FCA5A5"), zorder=6,
    )
    ax.text(
        xlim[0] + pad_x, ylim[1] - pad_y, q_titles[1],
        ha="left", va="top", fontsize=10.8, fontweight="bold", color="#92400E",
        bbox=dict(**q_style, facecolor="#FEF3C7", edgecolor="#FCD34D"), zorder=6,
    )
    ax.text(
        xlim[0] + pad_x, ylim[0] + pad_y, q_titles[2],
        ha="left", va="bottom", fontsize=10.8, fontweight="bold", color="#075985",
        bbox=dict(**q_style, facecolor="#E0F2FE", edgecolor="#7DD3FC"), zorder=6,
    )
    ax.text(
        xlim[1] - pad_x, ylim[0] + pad_y, q_titles[3],
        ha="right", va="bottom", fontsize=10.8, fontweight="bold", color="#166534",
        bbox=dict(**q_style, facecolor="#DCFCE7", edgecolor="#86EFAC"), zorder=6,
    )

    sub_df = df.dropna(subset=[x_col, y_col]).copy()
    sub_df["x"] = sub_df[x_col]
    sub_df["y"] = sub_df[y_col]

    unch = sub_df[sub_df["status"] == "unchanged"]
    rew = sub_df[sub_df["status"] == "rework"]
    buf = sub_df[sub_df["status"] == "buff"]
    nerf = sub_df[sub_df["status"] == "nerf"]

    ax.scatter(unch["x"], unch["y"], s=54, c="#94A3B8", alpha=0.60, edgecolors="#475569", linewidths=0.7, marker="o", zorder=3)
    ax.scatter(rew["x"], rew["y"], s=95, c="#F59E0B", edgecolors="#FFFFFF", linewidths=1.3, marker="D", zorder=5)
    ax.scatter(buf["x"], buf["y"], s=110, c="#0284C7", edgecolors="#FFFFFF", linewidths=1.3, marker="^", zorder=5)
    ax.scatter(nerf["x"], nerf["y"], s=110, c="#DC2626", edgecolors="#FFFFFF", linewidths=1.3, marker="v", zorder=5)

    labeled = pd.concat([nerf, buf, rew], ignore_index=True)
    all_pts = sub_df[["x", "y"]].to_numpy()

    header_boxes = [
        (0.0, 24.5, 61.5, 70.0, 59.8),
        (75.5, 100.0, 61.5, 70.0, 59.8),
        (0.0, 24.5, 0.0, 8.5, 9.8),
        (75.5, 100.0, 0.0, 8.5, 9.8),
    ]
    lx, ly, overlaps = optimize_labels(labeled, all_pts, xlim, ylim, x_split, y_split, header_boxes)

    style_map = {
        "nerf":   ("#B91C1C", "#FEF2F2", "#FCA5A5"),
        "buff":   ("#0369A1", "#F0F9FF", "#7DD3FC"),
        "rework": ("#B45309", "#FFFBEB", "#FCD34D"),
    }
    for i, row in labeled.iterrows():
        txt_c, bg_c, bd_c = style_map[row["status"]]
        ax.annotate(
            row["name_zhs"],
            xy=(row["x"], row["y"]),
            xytext=(lx[i], ly[i]),
            ha="center", va="center",
            fontsize=8.9, fontweight="bold", color=txt_c,
            bbox=dict(boxstyle="round,pad=0.19", facecolor=bg_c, edgecolor=bd_c, lw=0.85, alpha=0.94),
            arrowprops=dict(arrowstyle="-", color=txt_c, lw=0.90, alpha=0.72, shrinkA=2, shrinkB=4),
            zorder=7,
        )

    ax.set_xlabel(xlabel, fontsize=12.5, fontweight="bold", labelpad=10, color="#0F172A")
    ax.set_ylabel(ylabel, fontsize=12.5, fontweight="bold", labelpad=10, color="#0F172A")
    ax.set_title(title, fontsize=15.0, fontweight="bold", pad=42, color="#0F172A")

    legend_handles = [
        Line2D([0], [0], marker="v", color="w", label=f"v0.114.0 削弱 ({len(nerf)} 张)", markerfacecolor="#DC2626", markeredgecolor="#FFFFFF", markersize=11),
        Line2D([0], [0], marker="^", color="w", label=f"v0.114.0 增强 ({len(buf)} 张)", markerfacecolor="#0284C7", markeredgecolor="#FFFFFF", markersize=11),
        Line2D([0], [0], marker="D", color="w", label=f"v0.114.0 重做 ({len(rew)} 张)", markerfacecolor="#F59E0B", markeredgecolor="#FFFFFF", markersize=9.5),
        Line2D([0], [0], marker="o", color="w", label=f"v0.114.0 未改动/平调 ({len(unch)} 张)", markerfacecolor="#94A3B8", markeredgecolor="#475569", markersize=8),
    ]
    if add_diag:
        legend_handles.append(Line2D([0], [0], linestyle="-.", color="#94A3B8", lw=1.2, label="Lift = 因果强度 等值参考线"))

    ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.008),
        ncol=len(legend_handles),
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=9.6,
    )

    fig.tight_layout()
    for d in (OUT_DIR_1, OUT_DIR_2):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / out_name, dpi=240, bbox_inches="tight")
    plt.close(fig)

    print(f"[{out_name}] labeled={len(labeled)} (nerf={len(nerf)}, buff={len(buf)}, rework={len(rew)}), residual_overlaps={overlaps}")


def main():
    df = pd.read_csv(SUMM_PATH)
    d0 = json.loads(M0_PATH.read_text(encoding="utf-8"))
    d1 = json.loads(M1_PATH.read_text(encoding="utf-8"))

    wr_map = {}
    for cid in df["card_id"]:
        r0 = [r for r in d0["rows"] if r["id"] == cid and not r["upgraded"]]
        r1 = [r for r in d1["rows"] if r["id"] == cid and not r["upgraded"]]
        picks = (r0[0]["picks"] if r0 else 0) + (r1[0]["picks"] if r1 else 0)
        wins = (r0[0]["wins"] if r0 else 0) + (r1[0]["wins"] if r1 else 0)
        if picks > 0:
            wr_map[cid] = (wins / picks) * 100.0

    base_wr = (
        d0["baseline_win_rate"] * d0["character_runs"]
        + d1["baseline_win_rate"] * d1["character_runs"]
    ) / (d0["character_runs"] + d1["character_runs"])

    oof = pd.read_parquet(OOF_PATH)
    run_wr = oof.groupby("run_id")["won"].first()
    rs_runs = oof.loc[(oof["card_id"] == "RAPID_SHOT") & (oof["treatment"] == 1), "run_id"].unique()
    if len(rs_runs):
        emp_lift = float(run_wr.loc[rs_runs].mean() - run_wr.mean())
        df.loc[df["card_id"] == "RAPID_SHOT", "native_lift"] = emp_lift
        wr_map["RAPID_SHOT"] = base_wr + emp_lift * 100.0

    df["causal_pct"] = df["weighted_delta_eb"] * 100.0
    df["carry_wr_pct"] = df["card_id"].map(wr_map)
    df["pick_rate_pct"] = df["pick_rate"] * 100.0
    df["lift_pct"] = df["native_lift"] * 100.0
    df["status"] = df["card_id"].map(status_of)

    # 1. Causal vs Lift
    render_chart(
        df=df, x_col="causal_pct", y_col="lift_pct", x_split=0.0, y_split=0.0,
        xlim=(-27.5, 26.5), ylim=(-16.0, 20.5),
        title="愚者 (The Fool) 卡牌因果强度 vs 表观 Lift 四象限对照图（v0.114.0 调整标注）",
        xlabel="卡牌因果强度  $\\Delta p_x$（控制局势与玩家水平后的 do-演算胜率差，百分点 %）",
        ylabel="表观胜率增益  Lift（百分点 %）",
        q_titles=(
            "第一象限：真强卡共识区\n(因果 > 0, Lift > 0)",
            "第二象限：幸存者偏差 / 顺风假强区\n(因果 ≤ 0, Lift > 0)",
            "第三象限：真弱卡共识区\n(因果 ≤ 0, Lift ≤ 0)",
            "第四象限：逆风救火 / 被低估区\n(因果 > 0, Lift ≤ 0)",
        ),
        x_line_label="因果 = 0%", y_line_label="Lift = 0%",
        out_name="causal_vs_lift_v0114.png",
        add_diag=True,
    )

    # 2. Causal vs Carrying Win Rate
    render_chart(
        df=df, x_col="causal_pct", y_col="carry_wr_pct", x_split=0.0, y_split=base_wr,
        xlim=(-27.5, 26.5), ylim=(11.0, 62.0),
        title="愚者 (The Fool) 卡牌因果强度 vs 携带胜率 四象限对照图（v0.114.0 调整标注）",
        xlabel="卡牌因果强度  $\\Delta p_x$（控制局势与玩家水平后的 do-演算胜率差，百分点 %）",
        ylabel="携带该卡的终局通关胜率  Win Rate（%）",
        q_titles=(
            f"第一象限：高胜率真强区\n(因果 > 0, 携带胜率 > {base_wr:.1f}%)",
            f"第二象限：顺风搭车 / 假高胜率区\n(因果 ≤ 0, 携带胜率 > {base_wr:.1f}%)",
            f"第三象限：低胜率真弱区\n(因果 ≤ 0, 携带胜率 ≤ {base_wr:.1f}%)",
            f"第四象限：逆风抗压 / 低胜率好卡区\n(因果 > 0, 携带胜率 ≤ {base_wr:.1f}%)",
        ),
        x_line_label="因果 = 0%", y_line_label=f"基准胜率 {base_wr:.1f}%",
        out_name="causal_vs_winrate_v0114.png",
    )

    # 3. Causal vs Pick Rate
    render_chart(
        df=df, x_col="causal_pct", y_col="pick_rate_pct", x_split=0.0, y_split=25.0,
        xlim=(-27.5, 26.5), ylim=(-4.0, 98.0),
        title="愚者 (The Fool) 卡牌因果强度 vs 抓取率 四象限对照图（v0.114.0 调整标注）",
        xlabel="卡牌因果强度  $\\Delta p_x$（控制局势与玩家水平后的 do-演算胜率差，百分点 %）",
        ylabel="卡牌抓取率  Pick Rate（%，出现时被选中的比例）",
        q_titles=(
            "第一象限：热门真强区\n(因果 > 0, 抓取率 > 25%)",
            "第二象限：高抓陷阱 / 高频过热区\n(因果 ≤ 0, 抓取率 > 25%)",
            "第三象限：冷门真弱区\n(因果 ≤ 0, 抓取率 ≤ 25%)",
            "第四象限：冷门遗珠 / 被低估区\n(因果 > 0, 抓取率 ≤ 25%)",
        ),
        x_line_label="因果 = 0%", y_line_label="中位/均等抓取率 25.0%",
        out_name="causal_vs_pickrate_v0114.png",
    )

    # 4. Pick Rate vs Carrying Win Rate
    render_chart(
        df=df, x_col="pick_rate_pct", y_col="carry_wr_pct", x_split=25.0, y_split=base_wr,
        xlim=(-4.0, 98.0), ylim=(11.0, 62.0),
        title="愚者 (The Fool) 卡牌抓取率 vs 携带胜率 四象限对照图（v0.114.0 调整标注）",
        xlabel="卡牌抓取率  Pick Rate（%，出现时被选中的比例）",
        ylabel="携带该卡的终局通关胜率  Win Rate（%）",
        q_titles=(
            f"第一象限：高抓高胜率区\n(抓取率 > 25%, 携带胜率 > {base_wr:.1f}%)",
            f"第二象限：低抓高胜率区\n(抓取率 ≤ 25%, 携带胜率 > {base_wr:.1f}%)",
            f"第三象限：低抓低胜率区\n(抓取率 ≤ 25%, 携带胜率 ≤ {base_wr:.1f}%)",
            f"第四象限：高抓低胜率区\n(抓取率 > 25%, 携带胜率 ≤ {base_wr:.1f}%)",
        ),
        x_line_label="抓取率基准 25.0%", y_line_label=f"基准胜率 {base_wr:.1f}%",
        out_name="pickrate_vs_winrate_v0114.png",
    )

    # 5. Pick Rate vs Lift
    render_chart(
        df=df, x_col="pick_rate_pct", y_col="lift_pct", x_split=25.0, y_split=0.0,
        xlim=(-4.0, 98.0), ylim=(-16.0, 21.5),
        title="愚者 (The Fool) 卡牌抓取率 vs 表观 Lift 四象限对照图（v0.114.0 调整标注）",
        xlabel="卡牌抓取率  Pick Rate（%，出现时被选中的比例）",
        ylabel="表观胜率增益  Lift（百分点 %）",
        q_titles=(
            "第一象限：高抓正 Lift 区\n(抓取率 > 25%, Lift > 0)",
            "第二象限：低抓正 Lift 区\n(抓取率 ≤ 25%, Lift > 0)",
            "第三象限：低抓负 Lift 区\n(抓取率 ≤ 25%, Lift ≤ 0)",
            "第四象限：高抓负 Lift 区\n(抓取率 > 25%, Lift ≤ 0)",
        ),
        x_line_label="抓取率基准 25.0%", y_line_label="Lift = 0%",
        out_name="pickrate_vs_lift_v0114.png",
    )

    # 6. Carrying Win Rate vs Lift
    render_chart(
        df=df, x_col="carry_wr_pct", y_col="lift_pct", x_split=base_wr, y_split=0.0,
        xlim=(11.0, 58.0), ylim=(-16.0, 21.5),
        title="愚者 (The Fool) 携带胜率 vs 表观 Lift 四象限对照图（v0.114.0 调整标注）",
        xlabel="携带该卡的终局通关胜率  Win Rate（%）",
        ylabel="表观胜率增益  Lift（百分点 %）",
        q_titles=(
            f"第一象限：胜率与 Lift 双高区\n(携带胜率 > {base_wr:.1f}%, Lift > 0)",
            f"第二象限：低胜率正 Lift 区\n(携带胜率 ≤ {base_wr:.1f}%, Lift > 0)",
            f"第三象限：胜率与 Lift 双低区\n(携带胜率 ≤ {base_wr:.1f}%, Lift ≤ 0)",
            f"第四象限：高胜率负 Lift 区\n(携带胜率 > {base_wr:.1f}%, Lift ≤ 0)",
        ),
        x_line_label=f"基准胜率 {base_wr:.1f}%", y_line_label="Lift = 0%",
        out_name="winrate_vs_lift_v0114.png",
    )


if __name__ == "__main__":
    main()
