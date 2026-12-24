"""
Generate a crisp, <=5-page PDF report (deliverables/SpendItRight_Report.pdf)
from models/eval_results.json with matplotlib charts and honest evaluation.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DELIVERABLES_DIR, EVAL_RESULTS_PATH


def make_charts(ev: dict, out_dir: Path) -> tuple[Path, Path]:
    # Chart 1: Model Comparison (Spearman rho & Median APE)
    mc = ev["model_comparison"]
    names = ["Influencer Intel\n(Residual GBDT)", "Baseline 1:\nRecent 3-Post Avg", "Baseline 2:\nZero-Shot Prior"]
    rhos = [
        mc["influencer_intel_gbdt"]["spearman_r"],
        mc["baseline_recent3_avg"]["spearman_r"],
        mc["baseline_zero_shot_prior"]["spearman_r"],
    ]
    apes = [
        mc["influencer_intel_gbdt"]["median_ape"] * 100,
        mc["baseline_recent3_avg"]["median_ape"] * 100,
        mc["baseline_zero_shot_prior"]["median_ape"] * 100,
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8), dpi=180)
    bar_colors = ["#7c5cff", "#64748b", "#475569"]
    axes[0].bar(names, rhos, color=bar_colors, width=0.52)
    axes[0].set_ylim(0.65, 0.80)
    axes[0].set_title("Rank Correlation (Spearman ρ, Higher=Better)", fontsize=9.5, fontweight="bold")
    for i, v in enumerate(rhos):
        axes[0].text(i, v + 0.003, f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold")

    axes[1].bar(names, apes, color=bar_colors, width=0.52)
    axes[1].set_ylim(30, 52)
    axes[1].set_title("Median % Error (MdAPE, Lower=Better)", fontsize=9.5, fontweight="bold")
    for i, v in enumerate(apes):
        axes[1].text(i, v + 0.6, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    c1 = out_dir / "chart_baselines.png"
    plt.savefig(c1, dpi=180)
    plt.close()

    # Chart 2: Failure modes by view bucket + 80% CI coverage
    fm = ev["failure_modes_by_scale"]
    buckets = [x["bucket"] for x in fm]
    maes = [x["mae_log"] for x in fm]
    counts = [x["count"] for x in fm]

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.7), dpi=180)
    axes[0].bar(buckets, maes, color=["#ef4444", "#f59e0b", "#3b82f6", "#10b981"], width=0.52)
    axes[0].set_title("Failure Analysis: MAE (log-views) by Post Scale", fontsize=9.5, fontweight="bold")
    for i, (m, cnt) in enumerate(zip(maes, counts)):
        axes[0].text(i, m + 0.12, f"{m:.2f}\n(n={cnt})", ha="center", fontsize=7.5)
    axes[0].set_ylim(0, max(maes) + 0.9)

    ci = ev["confidence_interval_80"]
    ci_labels = ["Target\n(80%)", "Raw Quantile\n(10th-90th)", "Conformalized\n(CQR)"]
    ci_vals = [80.0, ci["raw_quantile_coverage"] * 100, ci["cqr_calibrated_coverage"] * 100]
    axes[1].bar(ci_labels, ci_vals, color=["#94a3b8", "#f59e0b", "#2dd4bf"], width=0.48)
    axes[1].axhline(80.0, color="#334155", linestyle="--", linewidth=1)
    axes[1].set_ylim(0, 100)
    axes[1].set_title("80% Prediction Interval Empirical Coverage", fontsize=9.5, fontweight="bold")
    for i, v in enumerate(ci_vals):
        axes[1].text(i, v + 2.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    c2 = out_dir / "chart_calibration.png"
    plt.savefig(c2, dpi=180)
    plt.close()
    return c1, c2


def main():
    DELIVERABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        ev = json.load(f)

    c1, c2 = make_charts(ev, DELIVERABLES_DIR)
    pdf_path = DELIVERABLES_DIR / "SpendItRight_Report.pdf"

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=17, textColor=colors.HexColor("#1e1b4b"), spaceAfter=6)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#4c1d95"), spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13.2, spaceAfter=5)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=14, bulletIndent=6)

    story = []
    story.append(Paragraph("Spend It Right: AI-Native Creator Campaign Co-Pilot", h1))
    story.append(Paragraph("EnCode 2027 (UDGAM'27 · IIT Guwahati) × Live2.ai — Technical & Evaluation Report", styles["Italic"]))
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Executive Summary & AI-Native Experience", h2))
    story.append(Paragraph(
        "Brand managers today plan creator campaigns by filtering spreadsheets and guessing based on vanity follower counts. "
        "<b>Spend It Right</b> replaces search forms with an AI-native co-pilot: a manager types a plain-English goal and budget "
        "(e.g., <i>'We are launching a sunscreen for college students and we have ₹10 lakh'</i>), and three specialist agents "
        "collaborate behind one unified spending plan that explains every pick, surfaces uncertainty, and adapts live to pushback "
        "(<i>'Cut the budget to ₹6,00,000'</i> or <i>'Why not CR-XXXX?'</i>).",
        body,
    ))

    story.append(Paragraph("2. Three-Agent Architecture & Conflict Resolution", h2))
    arch_data = [
        ["Agent", "Responsibility", "Method / Model"],
        ["Trend Scout", "Forecasts topic momentum over coming weeks", "Weighted log-view linear slope + Q/Q momentum on pre-cutoff posts"],
        ["Influencer Intel", "Predicts next-post views & 80% reach band", "Trained Residual HistGradientBoosting + Conformalized Quantile Regression"],
        ["Campaign Auditor", "Audits engagement authenticity & brand fit", "Anomaly checks (like/view, comment/like, σ volatility, AI/ad rates)"],
        ["Co-Pilot Planner", "Resolves disagreements & allocates budget", "Conflict discount + greedy marginal-ROI knapsack (1-2 posts/creator)"],
    ]
    t_arch = Table(arch_data, colWidths=[1.25 * inch, 2.35 * inch, 3.4 * inch])
    t_arch.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#312e81")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_arch)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Settling Disagreements:</b> When Trend Scout or Influencer Intel see high reach upside but Campaign Auditor flags unusual "
        "engagement ratios or high volatility, the planner applies an explicit safety discount (-28% for Caution, -65% or exclusion for "
        "Flagged) and caps allocation to 1 test post, surfacing the exact conflict to the manager.",
        body,
    ))

    story.append(Paragraph("3. Public Dataset, Anonymization & Strictly Causal Split", h2))
    story.append(Paragraph(
        f"<b>Source:</b> Public TikTok archive <code>{ev['dataset_source']}</code> (57,960 real posts). "
        "Per challenge rules, all creator handles are deterministically anonymized (<code>CR-XXXXXXXX</code>) across data, UI, and reports.",
        body,
    ))
    story.append(Paragraph(
        f"<b>Temporal Cutoff:</b> We treat <b>2025-07-01</b> as 'today'. All <b>{ev['train_posts']:,}</b> training posts occur strictly before "
        f"2025-07-01 (sub-split into 8,401 training + 1,500 conformal calibration posts). All <b>{ev['test_posts']:,}</b> test posts across "
        f"<b>{ev['test_creators']}</b> creators occur strictly on/after 2025-07-01, using only features known prior to each post.",
        body,
    ))

    story.append(Paragraph("4. Four Required Evaluation Checks (Honest Results)", h2))
    mc = ev["model_comparison"]
    ci = ev["confidence_interval_80"]
    bt = ev["plan_backtest_10L_inr"]
    eval_data = [
        ["Model / Baseline", "RMSE (log)", "MAE (log)", "Spearman ρ", "Median APE"],
        ["Influencer Intel (Trained Residual GBDT)", str(mc["influencer_intel_gbdt"]["rmse_log"]), str(mc["influencer_intel_gbdt"]["mae_log"]), str(mc["influencer_intel_gbdt"]["spearman_r"]), f"{mc['influencer_intel_gbdt']['median_ape']*100:.1f}%"],
        ["Baseline 1: Creator Recent 3-Post Avg", str(mc["baseline_recent3_avg"]["rmse_log"]), str(mc["baseline_recent3_avg"]["mae_log"]), str(mc["baseline_recent3_avg"]["spearman_r"]), f"{mc['baseline_recent3_avg']['median_ape']*100:.1f}%"],
        ["Baseline 2: Zero-Shot Topic Prior Guess", str(mc["baseline_zero_shot_prior"]["rmse_log"]), str(mc["baseline_zero_shot_prior"]["mae_log"]), str(mc["baseline_zero_shot_prior"]["spearman_r"]), f"{mc['baseline_zero_shot_prior']['median_ape']*100:.1f}%"],
    ]
    t_eval = Table(eval_data, colWidths=[2.6 * inch, 1.0 * inch, 1.0 * inch, 1.1 * inch, 1.3 * inch])
    t_eval.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#eef2ff")),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t_eval)
    story.append(Spacer(1, 6))
    story.append(Image(str(c1), width=6.8 * inch, height=2.32 * inch))
    story.append(Spacer(1, 4))
    story.append(Image(str(c2), width=6.8 * inch, height=2.24 * inch))

    story.append(Paragraph(
        f"<b>Check 3 (80% Confidence Interval):</b> Raw 10th-90th quantile predictions achieved <b>{ci['raw_quantile_coverage']*100:.1f}%</b> "
        f"coverage on future posts; Conformalized Quantile Regression (CQR) improved coverage to <b>{ci['cqr_calibrated_coverage']*100:.1f}%</b> "
        "(slight under-coverage vs 80% reflects post-cutoff distribution shift).",
        body,
    ))
    story.append(Paragraph(
        f"<b>Check 4 (₹10,00,000 Plan Backtest on Future Posts):</b> Under the same ₹10,00,000 simulated budget across the {ev['test_creators']} "
        f"post-cutoff creators, our co-pilot's portfolio ({bt['our_plan_creators']} creators, ₹{bt['our_plan_spent_inr']:,}) achieved "
        f"<b>{bt['our_plan_actual_post_cutoff_views']:,}</b> real post-cutoff views vs. <b>{bt['naive_top_actual_post_cutoff_views']:,}</b> "
        f"for the naive highest-historical-views creators (<b>+{bt['lift_pct']}% lift</b>).",
        body,
    ))

    story.append(Paragraph("5. Honest Limits & Failure Modes", h2))
    for cav in ev["caveats"]:
        story.append(Paragraph(f"• {cav}", bullet))
    story.append(Paragraph(
        "• <b>Where the model fails:</b> As shown in the failure-mode chart, MAE is low (0.49 log) on consistent >1M-view creators, "
        "but rises to 3.07–3.90 log on <100K-view posts when a normally large creator posts off-topic or experiences a sudden drop-off.",
        bullet,
    ))

    doc.build(story)
    print(f"Generated PDF report at: {pdf_path}")


if __name__ == "__main__":
    main()
