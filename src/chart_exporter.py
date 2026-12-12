"""Generate PNG charts and output summary screenshots for Banking Fraud Detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "screenshots"

BG_COLOR = "#0B0E14"
CARD_COLOR = "#141923"
GRID_COLOR = "#252D3D"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
FRAUD_ROSE = "#F43F5E"
LEGIT_TEAL = "#14B8A6"
AMBER_WARN = "#F59E0B"
BLUE_ACCENT = "#38BDF8"
GREEN_OK = "#10B981"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "calibri.ttf"]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _new_canvas(width: int = 1200, height: int = 680) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width, height), BG_COLOR)
    return img, ImageDraw.Draw(img)


def _draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, width: int = 1200) -> None:
    draw.rectangle([0, 0, width, 6], fill=FRAUD_ROSE)
    draw.text((48, 28), title, fill=TEXT_PRIMARY, font=_load_font(30, bold=True))
    draw.text((48, 68), subtitle, fill=TEXT_MUTED, font=_load_font(17))


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0])


def _truncate(text: str, max_len: int = 24) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def export_fraud_split_chart(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1000, 620)
    _draw_header(draw, "Transaction Mix: Legitimate vs. Fraudulent", "Class imbalance overview & total dollar exposure", 1000)

    fraud_cnt = int((df["Is_Fraud"] == 1).sum())
    legit_cnt = int((df["Is_Fraud"] == 0).sum())
    total = max(1, fraud_cnt + legit_cnt)
    fraud_usd = float(df.loc[df["Is_Fraud"] == 1, "Amount_USD"].sum())
    legit_usd = float(df.loc[df["Is_Fraud"] == 0, "Amount_USD"].sum())

    cx, cy, r_outer, r_inner = 300, 355, 175, 95
    bbox = [cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer]
    fraud_angle = max(10.0, 360.0 * fraud_cnt / total)
    draw.pieslice(bbox, start=-90, end=-90 + fraud_angle, fill=FRAUD_ROSE, outline=BG_COLOR, width=3)
    draw.pieslice(bbox, start=-90 + fraud_angle, end=270, fill=LEGIT_TEAL, outline=BG_COLOR, width=3)
    draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=BG_COLOR)

    big_font = _load_font(32, bold=True)
    lbl_font = _load_font(16)
    rate_str = f"{100.0 * fraud_cnt / total:.2f}%"
    draw.text((cx - _text_width(draw, rate_str, big_font) // 2, cy - 26), rate_str, fill=FRAUD_ROSE, font=big_font)
    s_str = "Fraud Rate"
    draw.text((cx - _text_width(draw, s_str, lbl_font) // 2, cy + 16), s_str, fill=TEXT_MUTED, font=lbl_font)

    for idx, (label, cnt, usd, col) in enumerate(
        [
            ("Legitimate Transactions", legit_cnt, legit_usd, LEGIT_TEAL),
            ("Fraudulent Transactions", fraud_cnt, fraud_usd, FRAUD_ROSE),
        ]
    ):
        y0 = 225 + idx * 145
        draw.rounded_rectangle([545, y0, 935, y0 + 115], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
        draw.rectangle([545, y0, 557, y0 + 115], fill=col)
        draw.text((578, y0 + 18), label, fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
        draw.text((578, y0 + 52), f"{cnt:,} tx  ({100.0 * cnt / total:.2f}%)", fill=TEXT_MUTED, font=_load_font(16))
        draw.text((578, y0 + 78), f"Volume: ${usd:,.0f}", fill=col, font=_load_font(16, bold=True))

    img.save(out_path)


def export_rate_bar_chart(
    rows: list[dict[str, Any]],
    label_key: str,
    title: str,
    subtitle: str,
    bar_color: str,
    out_path: Path,
) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, title, subtitle)

    ordered = list(reversed(rows[:10]))
    if not ordered:
        img.save(out_path)
        return

    max_rate = max(1.0, max(float(r["fraud_rate_pct"]) for r in ordered))
    x0, y0, x1, y1 = 290, 135, 990, 600
    lbl_font = _load_font(17)
    val_font = _load_font(16, bold=True)

    for step in range(5):
        gx = int(x0 + (x1 - x0) * step / 4)
        draw.line([(gx, y0), (gx, y1)], fill=GRID_COLOR, width=1)
        tick = f"{max_rate * step / 4:.1f}%"
        draw.text((gx - _text_width(draw, tick, lbl_font) // 2, y1 + 12), tick, fill=TEXT_MUTED, font=lbl_font)

    row_h = (y1 - y0) / len(ordered)
    bar_h = max(18, int(row_h * 0.6))
    for idx, r in enumerate(ordered):
        cy = int(y0 + idx * row_h + (row_h - bar_h) / 2)
        rate = float(r["fraud_rate_pct"])
        bw = int((rate / max_rate) * (x1 - x0))
        draw.rounded_rectangle([x0, cy, max(x0 + 6, x0 + bw), cy + bar_h], radius=5, fill=bar_color)

        name = _truncate(str(r[label_key]), 24)
        draw.text((x0 - _text_width(draw, name, lbl_font) - 16, cy + 6), name, fill=TEXT_PRIMARY, font=lbl_font)
        draw.text((x0 + bw + 12, cy + 6), f"{rate:.2f}%  ({r['fraud_tx']} fraud)", fill=TEXT_PRIMARY, font=val_font)

    img.save(out_path)


def export_hourly_fraud_chart(analysis_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Hourly Fraud Rate Pattern (00:00 – 23:00)", "Late-night hours exhibit elevated fraud incidence relative to daytime volume")

    hourly = analysis_summary["hourly_fraud_rate"]
    if not hourly:
        img.save(out_path)
        return

    max_rate = max(2.0, max(float(h["fraud_rate_pct"]) for h in hourly))
    x0, y0, x1, y1 = 90, 145, 1130, 565
    axis_font = _load_font(14)

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        gval = max_rate * step / 4
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = f"{gval:.1f}%"
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    slot_w = (x1 - x0) / len(hourly)
    bar_w = max(12, int(slot_w * 0.65))
    for i, item in enumerate(hourly):
        hr = int(item["Hour_of_Day"])
        rate = float(item["fraud_rate_pct"])
        bx = int(x0 + i * slot_w + (slot_w - bar_w) / 2)
        bh = int((rate / max_rate) * (y1 - y0))
        col = FRAUD_ROSE if hr in {0, 1, 2, 3, 4, 5, 23} else BLUE_ACCENT
        if bh > 0:
            draw.rectangle([bx, y1 - bh, bx + bar_w, y1], fill=col)
        hr_lbl = f"{hr:02d}"
        draw.text((bx + (bar_w - _text_width(draw, hr_lbl, axis_font)) // 2, y1 + 12), hr_lbl, fill=TEXT_MUTED, font=axis_font)

    leg_font = _load_font(16, bold=True)
    draw.rectangle([860, 108, 878, 126], fill=FRAUD_ROSE)
    draw.text((886, 106), "Night Window (23–05h)", fill=TEXT_PRIMARY, font=leg_font)
    draw.rectangle([1070, 108, 1088, 126], fill=BLUE_ACCENT)
    draw.text((1096, 106), "Day", fill=TEXT_PRIMARY, font=leg_font)
    img.save(out_path)


def export_amount_comparison_chart(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Transaction Amount Distribution: Legit vs. Fraud", "Normalized density across Log-Amount USD buckets")

    legit_log = np.log10(df.loc[df["Is_Fraud"] == 0, "Amount_USD"].clip(lower=1.0).to_numpy())
    fraud_log = np.log10(df.loc[df["Is_Fraud"] == 1, "Amount_USD"].clip(lower=1.0).to_numpy())

    bins = np.linspace(0.8, 4.4, 13)
    l_hist, _ = np.histogram(legit_log, bins=bins, density=True)
    f_hist, _ = np.histogram(fraud_log, bins=bins, density=True)
    max_d = max(0.1, float(max(l_hist.max(), f_hist.max())))

    x0, y0, x1, y1 = 90, 145, 1130, 565
    axis_font = _load_font(14)

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = f"{max_d * step / 4:.2f}"
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    slot_w = (x1 - x0) / len(l_hist)
    sub_w = max(8, int(slot_w * 0.35))
    for i, (ld, fd) in enumerate(zip(l_hist, f_hist)):
        cx = x0 + i * slot_w + slot_w / 2
        lh = int((ld / max_d) * (y1 - y0))
        fh = int((fd / max_d) * (y1 - y0))
        if lh > 0:
            draw.rectangle([int(cx - sub_w - 2), y1 - lh, int(cx - 2), y1], fill=LEGIT_TEAL)
        if fh > 0:
            draw.rectangle([int(cx + 2), y1 - fh, int(cx + sub_w + 2), y1], fill=FRAUD_ROSE)

        if i % 2 == 0:
            dollar_lbl = f"${int(round(10 ** bins[i])):,}"
            draw.text((int(cx - _text_width(draw, dollar_lbl, axis_font) // 2), y1 + 12), dollar_lbl, fill=TEXT_MUTED, font=axis_font)

    leg_font = _load_font(16, bold=True)
    draw.rectangle([890, 108, 908, 126], fill=LEGIT_TEAL)
    draw.text((916, 106), "Legitimate", fill=TEXT_PRIMARY, font=leg_font)
    draw.rectangle([1030, 108, 1048, 126], fill=FRAUD_ROSE)
    draw.text((1056, 106), "Fraud", fill=TEXT_PRIMARY, font=leg_font)
    img.save(out_path)


def export_velocity_foreign_chart(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Fraud Rate by Velocity & Foreign Origin", "Compounding risk when high 1-hour velocity combines with foreign transactions")

    segments = [
        ("Domestic + Normal Vel (<3)", df[(df["Is_Foreign"] == 0) & (df["Velocity_1h"] < 3)]),
        ("Domestic + High Vel (≥3)", df[(df["Is_Foreign"] == 0) & (df["Velocity_1h"] >= 3)]),
        ("Foreign + Normal Vel (<3)", df[(df["Is_Foreign"] == 1) & (df["Velocity_1h"] < 3)]),
        ("Foreign + High Vel (≥3)", df[(df["Is_Foreign"] == 1) & (df["Velocity_1h"] >= 3)]),
    ]
    rates = [round(100.0 * float(seg["Is_Fraud"].mean()), 2) if len(seg) else 0.0 for _, seg in segments]
    counts = [len(seg) for _, seg in segments]
    max_r = max(5.0, max(rates) * 1.15)

    x0, y0, x1, y1 = 100, 145, 1120, 565
    axis_font = _load_font(15)
    val_font = _load_font(18, bold=True)

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = f"{max_r * step / 4:.1f}%"
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    colors = [LEGIT_TEAL, AMBER_WARN, BLUE_ACCENT, FRAUD_ROSE]
    slot_w = (x1 - x0) / len(segments)
    bar_w = int(slot_w * 0.5)

    for i, ((name, _), rate, cnt, col) in enumerate(zip(segments, rates, counts, colors)):
        bx = int(x0 + i * slot_w + (slot_w - bar_w) / 2)
        bh = int((rate / max_r) * (y1 - y0))
        draw.rounded_rectangle([bx, y1 - max(4, bh), bx + bar_w, y1], radius=8, fill=col)
        rlbl = f"{rate:.2f}% (n={cnt})"
        draw.text((bx + (bar_w - _text_width(draw, rlbl, val_font)) // 2, y1 - bh - 28), rlbl, fill=TEXT_PRIMARY, font=val_font)
        draw.text((bx + (bar_w - _text_width(draw, name, axis_font)) // 2, y1 + 16), name, fill=TEXT_PRIMARY, font=axis_font)

    img.save(out_path)


def export_confusion_matrix_chart(eval_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1000, 620)
    clf = eval_summary["classification_task"]
    lr = clf["logistic_regression"]
    cm = lr["confusion_matrix"]
    _draw_header(
        draw,
        "Fraud Classifier — Confusion Matrix",
        f"Class-Weighted Logistic Regression (ROC-AUC={lr['roc_auc']:.3f}, Threshold={clf['decision_threshold']})",
        1000,
    )

    cells = [
        ("True Legit (TN)", cm["tn"], GREEN_OK, 260, 210),
        ("False Alarm (FP)", cm["fp"], AMBER_WARN, 490, 210),
        ("Missed Fraud (FN)", cm["fn"], FRAUD_ROSE, 260, 390),
        ("Caught Fraud (TP)", cm["tp"], GREEN_OK, 490, 390),
    ]
    num_font = _load_font(40, bold=True)
    sub_font = _load_font(15, bold=True)
    hdr_font = _load_font(17, bold=True)

    draw.text((285, 165), "Predicted: Legit", fill=TEXT_MUTED, font=hdr_font)
    draw.text((515, 165), "Predicted: Fraud", fill=TEXT_MUTED, font=hdr_font)
    draw.text((85, 285), "Actual: Legit", fill=TEXT_MUTED, font=hdr_font)
    draw.text((80, 465), "Actual: Fraud", fill=TEXT_MUTED, font=hdr_font)

    for label, value, color, cx0, cy0 in cells:
        draw.rounded_rectangle([cx0, cy0, cx0 + 210, cy0 + 155], radius=12, fill=CARD_COLOR, outline=color, width=3)
        val_str = str(value)
        draw.text((cx0 + (210 - _text_width(draw, val_str, num_font)) // 2, cy0 + 38), val_str, fill=color, font=num_font)
        draw.text((cx0 + (210 - _text_width(draw, label, sub_font)) // 2, cy0 + 106), label, fill=TEXT_PRIMARY, font=sub_font)

    draw.rounded_rectangle([740, 210, 945, 545], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw.text((765, 232), "Fraud Metrics", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    for i, (m_name, m_val) in enumerate(
        [
            ("ROC-AUC", f"{lr['roc_auc']:.3f}"),
            ("Precision", f"{lr['precision']*100:.1f}%"),
            ("Recall", f"{lr['recall']*100:.1f}%"),
            ("F1 Score", f"{lr['f1_score']*100:.1f}%"),
        ]
    ):
        yy = 285 + i * 60
        draw.text((765, yy), m_name, fill=TEXT_MUTED, font=_load_font(16))
        draw.text((765, yy + 22), m_val, fill=TEXT_PRIMARY, font=_load_font(20, bold=True))

    img.save(out_path)


def export_feature_importance_chart(eval_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(
        draw,
        "Top Fraud Risk Drivers (Logistic Regression)",
        "Positive weights increase fraud risk; negative weights indicate protective signals",
    )

    weights = eval_summary["classification_task"]["top_feature_weights"][:10][::-1]
    max_abs = max(0.1, max(abs(w["weight"]) for w in weights))
    mid_x, span, y0, y1 = 690, 370, 140, 610
    lbl_font = _load_font(16)
    val_font = _load_font(15, bold=True)

    draw.line([(mid_x, y0), (mid_x, y1)], fill=TEXT_MUTED, width=2)
    row_h = (y1 - y0) / len(weights)
    bar_h = max(18, int(row_h * 0.58))

    for idx, item in enumerate(weights):
        cy = int(y0 + idx * row_h + (row_h - bar_h) / 2)
        wt = float(item["weight"])
        bw = int((abs(wt) / max_abs) * span)
        color = FRAUD_ROSE if wt >= 0 else LEGIT_TEAL
        if wt >= 0:
            draw.rounded_rectangle([mid_x, cy, mid_x + max(4, bw), cy + bar_h], radius=4, fill=color)
            draw.text((mid_x + bw + 10, cy + 4), f"+{wt:.2f}", fill=TEXT_PRIMARY, font=val_font)
        else:
            draw.rounded_rectangle([mid_x - max(4, bw), cy, mid_x, cy + bar_h], radius=4, fill=color)
            val_str = f"{wt:.2f}"
            draw.text((mid_x - bw - _text_width(draw, val_str, val_font) - 10, cy + 4), val_str, fill=TEXT_PRIMARY, font=val_font)
        draw.text((48, cy + 4), _truncate(item["feature"], 28), fill=TEXT_PRIMARY, font=lbl_font)

    draw.text((mid_x - 175, 108), "← Protective Signal", fill=LEGIT_TEAL, font=_load_font(16, bold=True))
    draw.text((mid_x + 15, 108), "Fraud Risk Signal →", fill=FRAUD_ROSE, font=_load_font(16, bold=True))
    img.save(out_path)


def export_output_screenshots(
    cleaning_report: dict[str, Any],
    analysis_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    screenshots_dir: Path = SCREENSHOTS_DIR,
) -> list[Path]:
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    lr = eval_summary["classification_task"]["logistic_regression"]
    fin = eval_summary["classification_task"]["financial_impact_test"]

    # 1. Dashboard Overview
    dash_path = screenshots_dir / "dashboard_overview.png"
    img, draw = _new_canvas(1400, 860)
    _draw_header(draw, "Fraud Detection in Banking — Dashboard Overview", "Streamlit + Altair Real-Time Risk & Transaction Analytics", 1400)

    kpis = [
        ("Transactions", f"{analysis_summary['total_transactions']:,}", BLUE_ACCENT),
        ("Fraud Cases", f"{analysis_summary['fraud_count']:,}", FRAUD_ROSE),
        ("Fraud Rate", f"{analysis_summary['fraud_rate_pct']}%", AMBER_WARN),
        ("Fraud Exposure", f"${analysis_summary['fraud_exposure_usd']:,.0f}", FRAUD_ROSE),
        ("Model ROC-AUC", f"{lr['roc_auc']:.3f}", GREEN_OK),
    ]
    for i, (lbl, val, accent) in enumerate(kpis):
        x0 = 48 + i * 265
        draw.rounded_rectangle([x0, 120, x0 + 245, 225], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
        draw.rectangle([x0, 120, x0 + 245, 126], fill=accent)
        draw.text((x0 + 18, 142), lbl, fill=TEXT_MUTED, font=_load_font(16))
        draw.text((x0 + 18, 174), val, fill=TEXT_PRIMARY, font=_load_font(27, bold=True))

    img.paste(Image.open(CHARTS_DIR / "01_fraud_vs_legit_split.png").resize((630, 390)), (48, 255))
    img.paste(Image.open(CHARTS_DIR / "02_fraud_rate_by_channel.png").resize((660, 390)), (692, 255))

    draw.rounded_rectangle([48, 668, 1352, 825], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw.text((70, 686), "Key Fraud Risk Insights", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    for idx, insight in enumerate(analysis_summary["key_insights"][:4]):
        draw.text((70, 722 + idx * 24), f"•  {insight}", fill=TEXT_MUTED, font=_load_font(15))
    img.save(dash_path)
    saved.append(dash_path)

    # 2. Data Cleaning & EDA summary
    eda_path = screenshots_dir / "eda_analysis_summary.png"
    img2, draw2 = _new_canvas(1300, 780)
    _draw_header(draw2, "Data Cleaning Audit & Fraud Risk Profiling", "Deduplication, negative-amount sanitization, imputation & risk breakdown", 1300)

    draw2.rounded_rectangle([48, 125, 630, 455], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw2.text((70, 145), "Data Cleaning Audit", fill=TEXT_PRIMARY, font=_load_font(22, bold=True))
    clean_lines = [
        f"Raw records loaded: {cleaning_report['raw_row_count']:,}",
        f"Cleaned records exported: {cleaning_report['cleaned_row_count']:,}",
        f"Duplicate Transaction_ID removed: {cleaning_report['rows_removed']}",
        f"Negative Amount_USD fixed: {cleaning_report['negative_amounts_fixed']} → 0",
        "Missing Channel/Merchant/Trust Score imputed → 0",
        "Derived: Amount_to_Avg_Ratio, Hour_of_Day, High_Velocity_Flag",
    ]
    for idx, line in enumerate(clean_lines):
        draw2.text((70, 195 + idx * 36), f"✓  {line}", fill=TEXT_PRIMARY if idx < 3 else GREEN_OK, font=_load_font(16))

    draw2.rounded_rectangle([660, 125, 1252, 455], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw2.text((682, 145), "Fraud vs. Legitimate Behavioral Profile", fill=TEXT_PRIMARY, font=_load_font(22, bold=True))
    prof = analysis_summary["profile_comparison"]
    stat_lines = [
        f"Mean Amount: Fraud ${prof['fraud_mean_amount_usd']:,.2f} vs. Legit ${prof['legit_mean_amount_usd']:,.2f}",
        f"Median Distance: Fraud {prof['fraud_median_distance_km']} km vs. Legit {prof['legit_median_distance_km']} km",
        f"Mean Device Trust: Fraud {prof['fraud_mean_trust_score']} vs. Legit {prof['legit_mean_trust_score']}",
        f"Mean 1h Velocity: Fraud {prof['fraud_mean_velocity_1h']} vs. Legit {prof['legit_mean_velocity_1h']}",
        f"Foreign Fraud Rate: {analysis_summary['foreign_vs_domestic_rate_pct']['foreign']}% vs. Domestic {analysis_summary['foreign_vs_domestic_rate_pct']['domestic']}%",
        f"Night Fraud Rate: {analysis_summary['night_vs_day_rate_pct']['night']}% vs. Day {analysis_summary['night_vs_day_rate_pct']['day']}%",
    ]
    for idx, line in enumerate(stat_lines):
        draw2.text((682, 195 + idx * 36), f"•  {line}", fill=TEXT_PRIMARY, font=_load_font(16))

    img2.paste(Image.open(CHARTS_DIR / "03_fraud_rate_by_merchant.png").resize((580, 290)), (48, 475))
    img2.paste(Image.open(CHARTS_DIR / "06_velocity_vs_distance_risk.png").resize((590, 290)), (660, 475))
    img2.save(eda_path)
    saved.append(eda_path)

    # 3. Prediction Models output screenshot
    ml_path = screenshots_dir / "prediction_models_output.png"
    img3, draw3 = _new_canvas(1300, 780)
    _draw_header(draw3, "Fraud Prediction Models — Evaluation Summary", "Class-Weighted Logistic Regression, Naive Bayes & Dollar Exposure Impact", 1300)

    clf = eval_summary["classification_task"]
    nb = clf["naive_bayes"]
    reg = eval_summary["regression_task"]["ridge_regression"]

    draw3.rounded_rectangle([48, 125, 635, 390], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw3.text((70, 145), "Imbalanced Classification (Test Set)", fill=TEXT_PRIMARY, font=_load_font(21, bold=True))
    draw3.text((70, 185), f"Train: {clf['train_samples']}  |  Test: {clf['test_samples']} ({clf['test_fraud_cases']} fraud cases)", fill=TEXT_MUTED, font=_load_font(14))
    draw3.text((70, 225), f"Weighted LogReg  →  ROC-AUC: {lr['roc_auc']:.3f}  |  F1: {lr['f1_score']*100:.1f}%", fill=GREEN_OK, font=_load_font(18, bold=True))
    draw3.text((70, 262), f"Naive Bayes        →  ROC-AUC: {nb['roc_auc']:.3f}  |  F1: {nb['f1_score']*100:.1f}%", fill=BLUE_ACCENT, font=_load_font(18, bold=True))
    draw3.text((70, 310), f"LogReg Precision: {lr['precision']*100:.1f}%  |  Recall: {lr['recall']*100:.1f}%", fill=TEXT_PRIMARY, font=_load_font(16, bold=True))

    draw3.rounded_rectangle([660, 125, 1252, 390], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw3.text((682, 145), "Financial Exposure & Risk Calibration", fill=TEXT_PRIMARY, font=_load_font(21, bold=True))
    draw3.text((682, 195), f"Fraud Prevented (Caught TP): ${fin['prevented_fraud_usd']:,.2f}", fill=GREEN_OK, font=_load_font(18, bold=True))
    draw3.text((682, 235), f"Missed Fraud Exposure (FN): ${fin['missed_fraud_usd']:,.2f}", fill=FRAUD_ROSE, font=_load_font(18, bold=True))
    draw3.text((682, 285), f"Ridge Loss Regressor MAE: {reg['mae_log_usd']} log-$  (R²: {reg['r2_score']})", fill=AMBER_WARN, font=_load_font(17, bold=True))

    img3.paste(Image.open(CHARTS_DIR / "07_model_confusion_matrix.png").resize((585, 355)), (48, 405))
    img3.paste(Image.open(CHARTS_DIR / "08_feature_importance.png").resize((590, 355)), (660, 405))
    img3.save(ml_path)
    saved.append(ml_path)

    return saved


def export_all_visuals(
    df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    analysis_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    charts_dir: Path = CHARTS_DIR,
    screenshots_dir: Path = SCREENSHOTS_DIR,
) -> dict[str, list[Path]]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = [
        charts_dir / "01_fraud_vs_legit_split.png",
        charts_dir / "02_fraud_rate_by_channel.png",
        charts_dir / "03_fraud_rate_by_merchant.png",
        charts_dir / "04_hourly_fraud_pattern.png",
        charts_dir / "05_amount_distribution_comparison.png",
        charts_dir / "06_velocity_vs_distance_risk.png",
        charts_dir / "07_model_confusion_matrix.png",
        charts_dir / "08_feature_importance.png",
    ]

    export_fraud_split_chart(df, chart_paths[0])
    export_rate_bar_chart(
        analysis_summary["by_channel"],
        "Channel",
        "Fraud Rate (%) by Transaction Channel",
        "Online Web & Wire Transfer channels carry higher fraud concentration",
        FRAUD_ROSE,
        chart_paths[1],
    )
    export_rate_bar_chart(
        analysis_summary["by_merchant"],
        "Merchant_Category",
        "Fraud Rate (%) by Merchant Category",
        "High-value digital and retail categories lead fraud incidence",
        AMBER_WARN,
        chart_paths[2],
    )
    export_hourly_fraud_chart(analysis_summary, chart_paths[3])
    export_amount_comparison_chart(df, chart_paths[4])
    export_velocity_foreign_chart(df, chart_paths[5])
    export_confusion_matrix_chart(eval_summary, chart_paths[6])
    export_feature_importance_chart(eval_summary, chart_paths[7])

    screenshots = export_output_screenshots(
        cleaning_report=cleaning_report,
        analysis_summary=analysis_summary,
        eval_summary=eval_summary,
        screenshots_dir=screenshots_dir,
    )
    return {"charts": chart_paths, "screenshots": screenshots}
