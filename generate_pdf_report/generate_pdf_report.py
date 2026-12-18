"""Xuất báo cáo nghiên cứu hoàn chỉnh định dạng PDF (khổ A4, nhúng đủ 4 biểu đồ).

Chạy:
    C:\\Users\\lelam\\AppData\\Local\\Python\\bin\\python.exe generate_pdf_report.py

Đọc từ:
    - moran_out/summary.csv
    - moran_out/placebo.csv
    - moran_out/panel_results.csv
    - moran_out/plots/fig1..fig4.png (tự vẽ bổ sung nếu thiếu)

Xuất ra:
    - moran_out/DDOS_Spatial_Report.pdf
"""
from __future__ import annotations

import base64
import html
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

OUT_DIR = DIR / "moran_out"
PLOTS_DIR = OUT_DIR / "plots"

PLOT_FILES = (
    "fig1_placebo_dist.png",
    "fig2_moran_axes_comparison.png",
    "fig3_panel_eta_coef.png",
    "fig4_east_europe_timeseries.png",
)


def read_csv_safe(path: Path) -> pd.DataFrame:
    """Đọc CSV và giữ nguyên mã 'NA' của Namibia."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def ensure_plots(panel_df: pd.DataFrame) -> None:
    """Kiểm tra moran_out/plots/ và vẽ bổ sung nếu thiếu biểu đồ."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    missing = [name for name in PLOT_FILES if not (PLOTS_DIR / name).exists()]
    if not missing:
        print("Da co du 4 bieu do trong", PLOTS_DIR)
        return

    print("Thieu bieu do:", missing, "-> dang ve bo sung bang panel_model.py...")
    import panel_model as pm

    pm.DIR = DIR
    pm.bw.DIR = DIR
    pm.OUT_DIR = OUT_DIR
    pm.PLOTS_DIR = PLOTS_DIR

    if "fig1_placebo_dist.png" in missing:
        pm.plot_fig1_placebo_dist()
    if "fig2_moran_axes_comparison.png" in missing:
        pm.plot_fig2_moran_axes_comparison()
    if "fig3_panel_eta_coef.png" in missing:
        pm.plot_fig3_panel_eta_coef(panel_df)
    if "fig4_east_europe_timeseries.png" in missing:
        pm.plot_fig4_east_europe_timeseries()


def encode_image_base64(path: Path) -> str:
    """Mã hóa PNG sang data URI base64 để nhúng trực tiếp khi in PDF."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def fmt_num(val: float, digits: int = 4, signed: bool = False) -> str:
    if pd.isna(val):
        return "—"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(float(val))


def fmt_p(val: float) -> str:
    if pd.isna(val):
        return "—"
    v = float(val)
    if v < 0.0001:
        return "< 0,0001"
    return f"{v:.4f}".replace(".", ",")


def fmt_vn(val: float, digits: int = 4, signed: bool = False) -> str:
    return fmt_num(val, digits=digits, signed=signed).replace(".", ",")


def fmt_int(val: float | int) -> str:
    if pd.isna(val):
        return "—"
    return f"{int(val):,}".replace(",", ".")


def get_summary_row(df: pd.DataFrame, s: str, var: str, resp: str, w: str) -> pd.Series:
    sub = df[(df["set"] == s) & (df["variant"] == var) & (df["resp"] == resp) & (df["W"] == w)]
    if sub.empty:
        raise KeyError(f"Khong tim thay dong summary.csv: {(s, var, resp, w)}")
    return sub.iloc[0]


def get_placebo_row(df: pd.DataFrame, s: str, var: str, w: str) -> pd.Series:
    sub = df[(df["set"] == s) & (df["variant"] == var) & (df["W"] == w)]
    if sub.empty:
        raise KeyError(f"Khong tim thay dong placebo.csv: {(s, var, w)}")
    return sub.iloc[0]


def get_panel_row(df: pd.DataFrame, s: str, var: str, resp: str, model: str) -> pd.Series:
    sub = df[(df["set"] == s) & (df["variant"] == var) & (df["resp"] == resp) & (df["model"] == model)]
    if sub.empty:
        raise KeyError(f"Khong tim thay dong panel_results.csv: {(s, var, resp, model)}")
    return sub.iloc[0]


def build_report_data(summary_df: pd.DataFrame, placebo_df: pd.DataFrame, panel_df: pd.DataFrame) -> dict:
    """Trích xuất toàn bộ số liệu động từ 3 bảng kết quả."""
    moran_specs = [
        ("W1", "Láng giềng địa lý toàn cầu (W1)"),
        ("W1_N2", "Láng giềng địa lý trên tập W2 (W1_N2)"),
        ("W2", "Mạng chính trị gộp chung (W2)"),
        ("W2prime", "Mạng chính trị bỏ cạnh địa lý (W2')"),
        ("W2_only_east_europe", "Trục Nga – Ukraine – Đông Âu (W2_only_east_europe)"),
        ("W2supp_other_geopolitics", "Nhóm siêu cường (W2supp_other_geopolitics)"),
        ("W2_only_israel_adversaries", "Nhóm Israel và các đối thủ (W2_only_israel_adversaries)"),
    ]
    moran_rows = []
    for wname, label in moran_specs:
        r = get_summary_row(summary_df, "A", "full", "log_ratio_w", wname)
        plc_p = "—"
        if wname in ("W2", "W2prime"):
            pr = get_placebo_row(placebo_df, "A", "full", wname)
            plc_p = fmt_vn(pr["p_emp"], 3)
        n_str = (
            f"{int(r['n_connected'])}/{int(r['n_nodes'])}"
            if int(r["n_connected"]) != int(r["n_nodes"])
            else f"{int(r['n_nodes'])}"
        )
        moran_rows.append({
            "label": label,
            "n_str": n_str,
            "n_edges": int(r["n_edges"]),
            "sd_i": fmt_vn(r["same_day_mean_I"], 4, signed=True),
            "sd_p": fmt_vn(r["same_day_mean_I_p"], 3),
            "st_i": fmt_vn(r["space_time_mean_I"], 4, signed=True),
            "st_p": fmt_vn(r["space_time_mean_I_p"], 3),
            "plc_p": plc_p,
            "highlight": wname in ("W2_only_east_europe", "W2supp_other_geopolitics"),
        })

    panel_specs = [
        ("A", "full", "log_ratio_w", "W1", "Tập A (đầy đủ) – W1"),
        ("A", "full", "log_ratio_w", "W1_N2", "Tập A (đầy đủ) – W1_N2"),
        ("A", "full", "log_ratio_w", "W2", "Tập A (đầy đủ) – W2"),
        ("A", "full", "log_ratio_w", "W2prime", "Tập A (đầy đủ) – W2'"),
        ("A", "full", "log_ratio_w", "W2supp_other_geopolitics", "Tập A (đầy đủ) – Nhóm siêu cường"),
        ("A", "full", "log_ratio_w", "W2_only_east_europe", "Tập A (đầy đủ) – Trục Đông Âu"),
        ("A", "notop5", "log_ratio_w", "W2_only_east_europe", "Tập A (bỏ top 5) – Trục Đông Âu"),
        ("C", "full", "log_ratio_w", "W2_only_east_europe", "Tập C (127 nước) – Trục Đông Âu"),
        ("A", "full", "lr_rank", "W2_only_east_europe", "Tập A (biến lr_rank) – Trục Đông Âu"),
        ("C", "full", "lr_rank", "W2_only_east_europe", "Tập C (biến lr_rank) – Trục Đông Âu"),
        ("A", "full", "log_ratio_w", "W1_N2+W2", "Tập A (kết hợp) – W1_N2 + W2"),
        ("C", "full", "log_ratio_w", "W1_N2+W2", "Tập C (kết hợp) – W1_N2 + W2"),
    ]
    panel_rows = []
    for s, var, resp, model, label in panel_specs:
        r = get_panel_row(panel_df, s, var, resp, model)
        if r["model_type"] == "single":
            eta_str = fmt_vn(r["eta"], 4, signed=True)
            se_str = fmt_vn(r["eta_se"], 4)
            p_str = fmt_p(r["eta_p"])
            is_sig = float(r["eta_p"]) < 0.05
        else:
            eta_str = f"η₁={fmt_vn(r['eta1_w1'], 4, True)}; η₂={fmt_vn(r['eta2_w2'], 4, True)}"
            se_str = f"{fmt_vn(r['eta1_se'], 4)}; {fmt_vn(r['eta2_se'], 4)}"
            p_str = f"{fmt_p(r['eta1_p'])}; {fmt_p(r['eta2_p'])}"
            is_sig = (float(r["eta1_p"]) < 0.05) or (float(r["eta2_p"]) < 0.05)

        panel_rows.append({
            "label": label,
            "n_obs": fmt_int(r["n_obs"]),
            "tau": fmt_vn(r["tau"], 4, signed=True),
            "eta": eta_str,
            "se": se_str,
            "p": p_str,
            "r2w": fmt_vn(r["r2_within"], 4),
            "highlight": model == "W2_only_east_europe",
            "sig": is_sig,
        })

    return {
        "moran_rows": moran_rows,
        "panel_rows": panel_rows,
        "plc_min_p": fmt_vn(placebo_df["p_emp"].min(), 2),
        "plc_max_p": fmt_vn(placebo_df["p_emp"].max(), 2),
        "plc_a_w2": get_placebo_row(placebo_df, "A", "full", "W2"),
        "plc_a_w2p": get_placebo_row(placebo_df, "A", "full", "W2prime"),
        "sd_w1": get_summary_row(summary_df, "A", "full", "log_ratio_w", "W1"),
        "sd_w1n2": get_summary_row(summary_df, "A", "full", "log_ratio_w", "W1_N2"),
        "sd_ee": get_summary_row(summary_df, "A", "full", "log_ratio_w", "W2_only_east_europe"),
        "sd_geo": get_summary_row(summary_df, "A", "full", "log_ratio_w", "W2supp_other_geopolitics"),
        "sd_il": get_summary_row(summary_df, "A", "full", "log_ratio_w", "W2_only_israel_adversaries"),
        "tau_min": fmt_vn(panel_df["tau"].min(), 2),
        "tau_max": fmt_vn(panel_df["tau"].max(), 2),
        "ee_a": get_panel_row(panel_df, "A", "full", "log_ratio_w", "W2_only_east_europe"),
        "ee_a_notop5": get_panel_row(panel_df, "A", "notop5", "log_ratio_w", "W2_only_east_europe"),
        "ee_c": get_panel_row(panel_df, "C", "full", "log_ratio_w", "W2_only_east_europe"),
        "ee_a_rank": get_panel_row(panel_df, "A", "full", "lr_rank", "W2_only_east_europe"),
        "ee_c_rank": get_panel_row(panel_df, "C", "full", "lr_rank", "W2_only_east_europe"),
        "geo_a": get_panel_row(panel_df, "A", "full", "log_ratio_w", "W2supp_other_geopolitics"),
        "geo_c": get_panel_row(panel_df, "C", "full", "log_ratio_w", "W2supp_other_geopolitics"),
        "geo_a_rank": get_panel_row(panel_df, "A", "full", "lr_rank", "W2supp_other_geopolitics"),
        "geo_c_rank": get_panel_row(panel_df, "C", "full", "lr_rank", "W2supp_other_geopolitics"),
        "w1_a": get_panel_row(panel_df, "A", "full", "log_ratio_w", "W1"),
        "w1_c": get_panel_row(panel_df, "C", "full", "log_ratio_w", "W1"),
        "w2_a": get_panel_row(panel_df, "A", "full", "log_ratio_w", "W2"),
        "w2p_a": get_panel_row(panel_df, "A", "full", "log_ratio_w", "W2prime"),
        "comb_a": get_panel_row(panel_df, "A", "full", "log_ratio_w", "W1_N2+W2"),
        "comb_c": get_panel_row(panel_df, "C", "full", "log_ratio_w", "W1_N2+W2"),
        "comb_a_rank": get_panel_row(panel_df, "A", "full", "lr_rank", "W1_N2+W2"),
        "comb_c_rank": get_panel_row(panel_df, "C", "full", "lr_rank", "W1_N2+W2"),
        "generated_at": datetime.now().strftime("%d/%m/%Y"),
    }


def render_print_html(data: dict, img_b64: dict[str, str]) -> str:
    """Tạo tài liệu HTML chuẩn in ấn A4, nhúng đủ 4 biểu đồ với lập luận tiết chế, chuẩn xác."""
    moran_trs = []
    for r in data["moran_rows"]:
        cls = ' class="row-highlight"' if r["highlight"] else ""
        moran_trs.append(
            f"<tr{cls}>"
            f"<td>{html.escape(r['label'])}</td>"
            f"<td class=\"num\">{html.escape(r['n_str'])}</td>"
            f"<td class=\"num\">{r['n_edges']}</td>"
            f"<td class=\"num\">{html.escape(r['sd_i'])}</td>"
            f"<td class=\"num\">{html.escape(r['sd_p'])}</td>"
            f"<td class=\"num\">{html.escape(r['st_i'])}</td>"
            f"<td class=\"num\">{html.escape(r['st_p'])}</td>"
            f"<td class=\"num\">{html.escape(r['plc_p'])}</td>"
            f"</tr>"
        )

    panel_trs = []
    for r in data["panel_rows"]:
        cls = ' class="row-highlight"' if r["highlight"] else ""
        p_cell = f"<strong>{html.escape(r['p'])}</strong>" if r["sig"] else html.escape(r["p"])
        panel_trs.append(
            f"<tr{cls}>"
            f"<td>{html.escape(r['label'])}</td>"
            f"<td class=\"num\">{html.escape(r['n_obs'])}</td>"
            f"<td class=\"num\">{html.escape(r['tau'])}</td>"
            f"<td class=\"num\">{html.escape(r['eta'])}</td>"
            f"<td class=\"num\">{html.escape(r['se'])}</td>"
            f"<td class=\"num\">{p_cell}</td>"
            f"<td class=\"num\">{html.escape(r['r2w'])}</td>"
            f"</tr>"
        )

    plc_w2 = data["plc_a_w2"]
    plc_w2p = data["plc_a_w2p"]
    sd_w1 = data["sd_w1"]
    sd_w1n2 = data["sd_w1n2"]
    sd_ee = data["sd_ee"]
    sd_geo = data["sd_geo"]
    sd_il = data["sd_il"]

    ee_a = data["ee_a"]
    ee_a_nt = data["ee_a_notop5"]
    ee_c = data["ee_c"]
    ee_a_rk = data["ee_a_rank"]
    ee_c_rk = data["ee_c_rank"]
    geo_a = data["geo_a"]
    geo_c = data["geo_c"]
    geo_a_rk = data["geo_a_rank"]
    geo_c_rk = data["geo_c_rank"]
    w1_a = data["w1_a"]
    w1_c = data["w1_c"]
    w2_a = data["w2_a"]
    w2p_a = data["w2p_a"]
    comb_a = data["comb_a"]
    comb_c = data["comb_c"]
    comb_a_rk = data["comb_a_rank"]
    comb_c_rk = data["comb_c_rank"]

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <title>Lan truyền không gian của tấn công DDoS lớp ứng dụng toàn cầu (2022–2025)</title>
  <style>
    @page {{
      size: A4 portrait;
      margin: 18mm 16mm 20mm 16mm;
      @bottom-center {{
        content: "Trang " counter(page) " / " counter(pages);
        font-family: "Segoe UI", Roboto, "DejaVu Sans", Arial, sans-serif;
        font-size: 8.5pt;
        color: #64748b;
      }}
    }}
    * {{
      box-sizing: border-box;
      -webkit-print-color-adjust: exact;
      print-color-adjust: exact;
    }}
    html, body {{
      margin: 0;
      padding: 0;
      background: #ffffff;
      color: #1e293b;
      font-family: "Segoe UI", Roboto, "DejaVu Sans", Arial, sans-serif;
      font-size: 10.3pt;
      line-height: 1.66;
    }}
    .doc {{
      width: 100%;
    }}
    header.title-block {{
      border-bottom: 1.5pt solid #cbd5e1;
      padding-bottom: 12pt;
      margin-bottom: 15pt;
    }}
    .kicker {{
      display: inline-block;
      font-size: 8.5pt;
      font-weight: 600;
      color: #1d4ed8;
      background: #eff6ff;
      border: 0.5pt solid #bfdbfe;
      border-radius: 4pt;
      padding: 2pt 8pt;
      margin-bottom: 6pt;
    }}
    h1 {{
      font-size: 19pt;
      line-height: 1.28;
      margin: 0 0 6pt 0;
      color: #0f172a;
      font-weight: 700;
    }}
    .subtitle-meta {{
      font-size: 9pt;
      color: #475569;
    }}
    .summary-strip {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8pt;
      margin: 12pt 0 2pt 0;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .stat-box {{
      background: #f8fafc;
      border: 0.7pt solid #e2e8f0;
      border-radius: 5pt;
      padding: 7pt 9pt;
    }}
    .stat-num {{
      font-size: 13pt;
      font-weight: 700;
      color: #0f172a;
      line-height: 1.2;
    }}
    .stat-num.accent {{ color: #b91c1c; }}
    .stat-lbl {{
      font-size: 8pt;
      color: #475569;
      margin-top: 2pt;
    }}
    h2 {{
      font-size: 13.5pt;
      font-weight: 700;
      color: #0f172a;
      margin: 18pt 0 8pt 0;
      padding-bottom: 4pt;
      border-bottom: 0.8pt solid #e2e8f0;
      break-after: avoid;
      page-break-after: avoid;
    }}
    p {{
      margin: 0 0 9pt 0;
      text-align: justify;
      hyphens: auto;
    }}
    code {{
      font-family: Consolas, "Courier New", monospace;
      font-size: 8.9pt;
      background: #f1f5f9;
      padding: 0.5pt 3.5pt;
      border-radius: 3pt;
      color: #0f172a;
    }}
    .equation {{
      background: #f8fafc;
      border: 0.7pt solid #e2e8f0;
      border-radius: 5pt;
      padding: 8pt 12pt;
      margin: 10pt 0;
      text-align: center;
      font-family: "Cambria Math", "Times New Roman", Georgia, serif;
      font-size: 11.2pt;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .callout {{
      background: #fffbeb;
      border-left: 3pt solid #d97706;
      padding: 9pt 12pt;
      margin: 12pt 0 4pt 0;
      font-size: 9.6pt;
      border-radius: 0 4pt 4pt 0;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .table-block {{
      margin: 12pt 0 14pt 0;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .table-caption {{
      font-size: 9.4pt;
      font-weight: 650;
      color: #0f172a;
      margin-bottom: 5pt;
      break-after: avoid;
      page-break-after: avoid;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 8.5pt;
      line-height: 1.4;
    }}
    th, td {{
      padding: 5pt 6pt;
      border-bottom: 0.6pt solid #e2e8f0;
      text-align: left;
    }}
    th {{
      background: #f1f5f9;
      color: #334155;
      font-weight: 650;
      border-top: 0.8pt solid #cbd5e1;
      border-bottom: 0.8pt solid #cbd5e1;
    }}
    td.num, th.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}
    tr.row-highlight {{
      background: #fef2f2;
    }}
    tr.row-highlight td:first-child {{
      font-weight: 650;
      color: #7f1d1d;
    }}
    figure {{
      margin: 12pt 0 14pt 0;
      padding: 8pt 10pt;
      border: 0.7pt solid #e2e8f0;
      border-radius: 5pt;
      background: #ffffff;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    figure img {{
      display: block;
      max-width: 100%;
      max-height: 106mm;
      width: auto;
      height: auto;
      margin: 0 auto;
    }}
    figcaption {{
      margin-top: 6pt;
      font-size: 8.7pt;
      color: #475569;
      line-height: 1.48;
      text-align: justify;
    }}
    .doc-footer {{
      margin-top: 16pt;
      padding-top: 7pt;
      border-top: 0.6pt solid #e2e8f0;
      font-size: 8pt;
      color: #64748b;
    }}
  </style>
</head>
<body>
  <main class="doc">
    <header class="title-block">
      <div class="kicker">Báo cáo phân tích thực nghiệm</div>
      <h1>Lan truyền không gian của tấn công DDoS lớp ứng dụng toàn cầu (2022–2025)</h1>
      <div class="subtitle-meta">Phân tích dữ liệu đo lường lưu lượng tấn công theo ngày bằng thống kê không gian và mô hình hồi quy bảng</div>
      <div class="summary-strip">
        <div class="stat-box">
          <div class="stat-num">170</div>
          <div class="stat-lbl">Quốc gia theo dõi liên tục</div>
        </div>
        <div class="stat-box">
          <div class="stat-num">1.430</div>
          <div class="stat-lbl">Ngày quan sát (2022–2025)</div>
        </div>
        <div class="stat-box">
          <div class="stat-num">243.100</div>
          <div class="stat-lbl">Dòng dữ liệu bảng cân bằng</div>
        </div>
        <div class="stat-box">
          <div class="stat-num accent">Đông Âu</div>
          <div class="stat-lbl">Trục địa chính trị có lan truyền</div>
        </div>
      </div>
    </header>

    <section>
      <h2>1. Bối cảnh nghiên cứu, công cụ và dữ liệu thực nghiệm</h2>
      <p>
        Nghiên cứu này đặt ra câu hỏi thực nghiệm trên bình diện toàn cầu: khi một quốc gia bất kỳ hứng chịu một đợt tấn công từ chối dịch vụ phân tán ở lớp ứng dụng (DDoS L7) tăng vọt so với nhịp độ bình thường, liệu cú sốc đó có kéo theo các quốc gia khác thông qua đường biên giới địa lý (<code>W1</code>) hay thông qua mạng lưới liên minh và đối đầu chính trị (<code>W2</code>) hay không. Để giải quyết bài toán này với độ phân giải thời gian theo từng ngày, toàn bộ quy trình thu thập, xử lý dữ liệu và ước lượng mô hình được triển khai bằng ngôn ngữ lập trình Python với các thư viện gồm <code>pandas</code> và <code>duckdb</code> để xử lý dữ liệu bảng lớn, <code>geopandas</code>, <code>libpysal</code> và <code>networkx</code> để dựng ma trận trọng số không gian, cùng <code>numpy</code>, <code>scipy</code> và <code>matplotlib</code> cho phần ước lượng mô hình kinh tế lượng bảng và trực quan hóa kết quả.
      </p>
      <p>
        Nguồn dữ liệu đầu vào được thu thập trực tiếp qua giao diện lập trình ứng dụng của Cloudflare Radar (nhánh thống kê tỷ trọng mục tiêu tấn công lớp 7 trên nhóm 200 quốc gia và vùng lãnh thổ đứng đầu mỗi ngày). Sau quá trình làm sạch, chuẩn hóa lưới ngày lịch liên tục từ ngày 01/01/2022 đến ngày 31/12/2025, loại bỏ 28 ngày đầu tiên làm cửa sổ tính đường nền trung vị (<code>baseline_28d</code>) và giữ nguyên khoảng trống ba ngày từ 03/11/2023 đến 05/11/2023 do hệ thống Cloudflare không ghi nhận số liệu, bộ dữ liệu hoàn chỉnh thu được gồm 170 quốc gia trong 1.430 ngày lịch, tạo thành một bảng cân bằng gồm 243.100 quan sát (từ 29/01/2022 đến 31/12/2025). Biến phân tích chính là <code>log_ratio_w</code>, phản ánh logarit tự nhiên của tỷ lệ lưu lượng tấn công ngày hiện tại so với trung vị 28 ngày liền trước và được cắt ngưỡng ngoại lai ở phân vị 1%–99% nhằm hạn chế sự chi phối của các giá trị nhảy vọt bất thường ở những vùng lãnh thổ nhỏ; song song với đó là biến <code>lr_rank</code> (xếp hạng phần trăm theo từng ngày) đóng vai trò thước đo kiểm tra độ vững phi tham số.
      </p>
      <p>
        So với các bộ dữ liệu sự cố an ninh mạng truyền thống được tổng hợp thủ công như DCID, nguồn dữ liệu đo lường tự động của Cloudflare Radar mang lại lợi thế lớn về tính tức thời theo ngày và độ phủ toàn cầu đồng nhất, tránh được độ trễ công bố hay thiên lệch truyền thông vốn chỉ ghi nhận các vụ việc lớn đã được báo chí đưa tin. Tuy nhiên, dữ liệu này cũng có một đặc thù kỹ thuật quan trọng cần lưu ý ngay từ đầu: quốc gia mục tiêu được xác định dựa trên quốc gia đăng ký thanh toán của khách hàng sử dụng dịch vụ chứ không nhất thiết trùng khớp với vị trí đặt máy chủ vật lý, do đó giả thuyết lây lan thuần túy theo biên giới địa lý tự nhiên vốn đã mang sẵn một độ nhiễu nền nhất định trong cách đo lường.
      </p>
      <p>
        Trên nền bảng dữ liệu đó, hai hệ thống ma trận trọng số không gian được xây dựng độc lập cho từng giả thuyết. Ma trận láng giềng địa lý <code>W1</code> được dựng từ bản đồ ranh giới hành chính thế giới Natural Earth tỷ lệ 1:10m, nối các quốc gia có chung biên giới trên đất liền, kết hợp nối các quốc đảo với ba láng giềng gần nhất theo khoảng cách tâm diện tích và loại bỏ các vùng lãnh thổ hải ngoại xa xôi của Pháp, Tây Ban Nha để tránh tạo ra các cặp hàng xóm địa lý giả tạo. Trong khi đó, mạng lưới chính trị <code>W2</code> được thiết lập cố định trên 25 quốc gia với 40 cạnh nối thuộc bốn trục quan hệ chính: trục Đông Âu quanh cuộc xung đột Nga – Ukraine cùng chín nước vành đai Bucharest Nine, khối sáu nước sáng lập lõi Liên minh Châu Âu, nhóm đồng minh hiệp ước của Mỹ tại khu vực châu Á – Thái Bình Dương, và nhóm Israel cùng các đối thủ khu vực Trung Đông. Ngoài ma trận <code>W2</code> gộp chung, nghiên cứu còn xây dựng thêm ma trận <code>W2'</code> (loại bỏ các cạnh trùng biên giới địa lý để tách riêng quan hệ chính trị thuần túy) cùng hai nhóm đối chứng phụ là khối chia sẻ tình báo Five Eyes và nhóm cạnh tranh giữa các siêu cường (<code>W2supp_other_geopolitics</code>).
      </p>
    </section>

    <section>
      <h2>2. Kiểm định đồng biến theo ngày và phép thử đối chứng ngẫu nhiên</h2>
      <p>
        Để đánh giá bước đầu xem các đợt bùng phát DDoS có xu hướng tụm lại theo mạng lưới địa lý hay chính trị hay không, nghiên cứu tính chỉ số tự tương quan không gian Moran's I cho từng ngày lịch trên hai chiều: đồng biến trong cùng ngày (xem các nước kết nối với nhau có cùng tăng hoặc cùng giảm bất thường trong cùng một ngày hay không) và tương quan không gian – thời gian trễ một ngày lịch (xem mức tăng hôm qua của các nước kết nối có đi kèm mức tăng hôm nay của nước tham chiếu hay không). Vì mỗi ngày đều có hàng trăm phép tính độc lập và mạng lưới <code>W2</code> có những nút trung tâm nối rất nhiều cạnh như Mỹ hay Nga, một chỉ số dương nhẹ vẫn có thể xuất hiện ngẫu nhiên do cấu trúc bậc của đồ thị. Để loại trừ sự trùng hợp này, mô hình thực hiện phép thử đối chứng ngẫu nhiên (placebo): giữ nguyên danh sách quốc gia và đúng số lượng cạnh của từng nước như trong mạng lưới thật, nhưng tráo ngẫu nhiên toàn bộ đối tác nối cặp qua 1.000 mạng lưới giả khác nhau.
      </p>
      <p>
        Kết quả tổng hợp trong Bảng 1 và Hình 1 cho thấy bức tranh toàn cầu tương đối phẳng lặng đối với các cấu trúc mạng lưới gộp chung. Trên tập đầy đủ 170 nước (tập A), mạng chính trị gộp chung <code>W2</code> đạt giá trị Moran's I trung bình cùng ngày là <code>{fmt_vn(plc_w2['actual_mean_I'], 4, True)}</code> với xác suất thực nghiệm trước 1.000 mạng lưới giả là <code>p_emp = {fmt_vn(plc_w2['p_emp'], 3)}</code>; ngay cả khi loại bỏ các cạnh trùng biên giới địa lý trong <code>W2'</code>, chỉ số thực tế tụt xuống <code>{fmt_vn(plc_w2p['actual_mean_I'], 4, True)}</code> và thấp hơn khoảng 89% số mạng lưới ngẫu nhiên (<code>p_emp = {fmt_vn(plc_w2p['p_emp'], 3)}</code>). Xuyên suốt mọi tập mẫu và biến thể kiểm định, xác suất <code>p_emp</code> của <code>W2</code> và <code>W2'</code> dao động từ <code>{data['plc_min_p']}</code> đến <code>{data['plc_max_p']}</code>, cho thấy việc gộp chung toàn bộ các liên minh và xung đột trên thế giới thành một mạng lưới duy nhất không tạo ra tín hiệu nổi trội hơn cấu trúc ngẫu nhiên. Tương tự, láng giềng địa lý <code>W1</code> toàn cầu (167 nước) và <code>W1_N2</code> (25 nước thuộc tập <code>W2</code>) chỉ có sự đồng biến nhẹ trong cùng ngày (<code>p = {fmt_vn(sd_w1['same_day_mean_I_p'], 3)}</code> và <code>p = {fmt_vn(sd_w1n2['same_day_mean_I_p'], 3)}</code>), nhưng tín hiệu này mất đi khi bước sang ngày hôm sau (<code>p = {fmt_vn(sd_w1['space_time_mean_I_p'], 3)}</code> và <code>p = {fmt_vn(sd_w1n2['space_time_mean_I_p'], 3)}</code>).
      </p>
      <p>
        Tuy nhiên, bức tranh thay đổi đáng kể khi các trục địa chính trị được tách riêng thay vì gộp chung vào một rổ. Như minh họa ở Hình 2 và Bảng 1, khi kiểm định độc lập từng nhóm nhỏ và chuẩn hóa theo kỳ vọng lý thuyết <code>I - E[I]</code>, dữ liệu làm lộ diện hai nhóm có tín hiệu rõ rệt ở cả cùng ngày lẫn trễ một ngày (đều đạt <code>p = {fmt_vn(sd_ee['same_day_mean_I_p'], 3)}</code> ở cả hai chiều): đó là trục Đông Âu quanh cuộc xung đột Nga – Ukraine (<code>W2_only_east_europe</code>, gồm 11 nước nối 19 cạnh với chỉ số cùng ngày đạt <code>{fmt_vn(sd_ee['same_day_mean_I'], 4, True)}</code> và trễ một ngày đạt <code>{fmt_vn(sd_ee['space_time_mean_I'], 4, True)}</code>) và nhóm cạnh tranh giữa các siêu cường (<code>W2supp_other_geopolitics</code>, gồm 6 nước với chỉ số cùng ngày đạt <code>{fmt_vn(sd_geo['same_day_mean_I'], 4, True)}</code> và trễ một ngày đạt <code>{fmt_vn(sd_geo['space_time_mean_I'], 4, True)}</code>). Ngược lại, cụm Trung Đông quanh Israel (<code>W2_only_israel_adversaries</code>, chỉ còn 2 cạnh kết nối trong dữ liệu do Iran và Syria vắng mặt trong panel) ghi nhận tương quan âm (<code>{fmt_vn(sd_il['same_day_mean_I'], 4, True)}</code> ở cả hai chiều, <code>p = {fmt_vn(sd_il['same_day_mean_I_p'], 3)}</code>). Nhìn rộng hơn, khi trộn nhiều trục có cấu trúc khác biệt và trái chiều vào chung một ma trận <code>W2</code>, các tín hiệu cục bộ đã bị pha loãng và triệt tiêu lẫn nhau.
      </p>

      <div class="table-block">
        <div class="table-caption">Bảng 1: Kết quả kiểm định Moran's I và phép thử ngẫu nhiên (placebo) trên tập A (biến <code>log_ratio_w</code>)</div>
        <table>
          <thead>
            <tr>
              <th>Ma trận mạng lưới</th>
              <th class="num">Số nút</th>
              <th class="num">Số cạnh</th>
              <th class="num">Moran's I cùng ngày</th>
              <th class="num">p cùng ngày</th>
              <th class="num">Moran's I trễ 1 ngày</th>
              <th class="num">p trễ 1 ngày</th>
              <th class="num">p ngẫu nhiên</th>
            </tr>
          </thead>
          <tbody>
            {''.join(moran_trs)}
          </tbody>
        </table>
      </div>

      <figure>
        <img src="{img_b64['fig1_placebo_dist.png']}" alt="Phân phối 1.000 mạng lưới ngẫu nhiên so với giá trị thực tế của W2 và W2'" />
        <figcaption><strong>Hình 1:</strong> Phân phối 1.000 mạng lưới ngẫu nhiên giữ nguyên bậc (placebo) so với giá trị Moran's I thực tế của <code>W2</code> và <code>W2'</code> trên tập A. Đường giá trị thực tế màu đỏ nằm bên trái ngưỡng phân vị 95% màu xanh lá ở cả hai đồ thị, cho thấy mạng chính trị gộp chung không tạo ra tương quan mạnh hơn cấu trúc ngẫu nhiên.</figcaption>
      </figure>

      <figure>
        <img src="{img_b64['fig2_moran_axes_comparison.png']}" alt="So sánh chỉ số Moran's I theo từng trục mạng lưới" />
        <figcaption><strong>Hình 2:</strong> So sánh độ lệch Moran's I so với kỳ vọng ngẫu nhiên <code>E[I]</code> (kèm khoảng tin cậy 95% hiệu chỉnh tự tương quan HAC) giữa các ma trận trên tập A. Chỉ hai nhóm tô đỏ là trục Đông Âu và nhóm siêu cường đạt <code>p &lt; 0,05</code> ở cả chiều cùng ngày lẫn chiều trễ một ngày.</figcaption>
      </figure>
    </section>

    <section>
      <h2>3. Bóc tách hiệu ứng lan truyền thực sự qua mô hình bảng có độ trễ</h2>
      <p>
        Mặc dù phép đo Moran's I trễ một ngày phát hiện được hai nhóm nổi bật ở Đông Âu và nhóm siêu cường, thống kê mô tả này vẫn chưa đủ căn cứ để kết luận một quốc gia bị tấn công hôm qua thực sự kéo theo quốc gia kết nối vào ngày hôm sau. Lý do nằm ở hai nguồn gây nhiễu cố hữu: thứ nhất, các đợt tấn công DDoS thường kéo dài nhiều ngày liên tiếp tại cùng một mục tiêu (tính tự quán tính), nên nếu hai nước đồng thời chịu chung một sự kiện vào ngày hôm qua thì đến hôm nay dư âm của cả hai vẫn tạo ra tương quan trễ dương giả tạo; thứ hai, những làn sóng botnet hoặc sự kiện công nghệ toàn cầu có thể đẩy lưu lượng nhiều nước lên cùng lúc trong vài ngày liền. Để bóc tách hiệu ứng lây lan chéo khỏi hai yếu tố nhiễu này, nghiên cứu ước lượng mô hình hồi quy bảng hiệu ứng cố định hai chiều (two-way fixed effects):
      </p>
      <div class="equation">
        y<sub>i,t</sub> = &tau;&thinsp;&middot;&thinsp;y<sub>i,t&minus;1</sub> + &eta;&thinsp;&middot;&thinsp;(W&thinsp;&middot;&thinsp;y<sub>t&minus;1</sub>)<sub>i</sub> + &mu;<sub>i</sub> + &delta;<sub>t</sub> + &varepsilon;<sub>i,t</sub>
      </div>
      <p>
        Trong phương trình này, biến <code>&mu;<sub>i</sub></code> hấp thụ đặc thù tĩnh riêng của từng quốc gia (như quy mô hạ tầng hay mức rủi ro nền quanh năm), biến <code>&delta;<sub>t</sub></code> hấp thụ các cú sốc chung toàn cầu của riêng từng ngày <code>t</code>, hệ số <code>&tau;</code> đo phần tự quán tính từ chính ngày hôm qua của quốc gia <code>i</code>, còn hệ số <code>&eta;</code> đo lường phần tác động lan truyền còn lại từ các nước kết nối hôm qua sang nước <code>i</code> hôm nay. Để đảm bảo tính nhất quán về mặt thời gian trước khoảng trống ba ngày 03–05/11/2023, độ trễ <code>t - 1</code> được đối chiếu nghiêm ngặt theo ngày lịch (<code>date - 1</code>) nên ngày 06/11/2023 tự động bị loại khỏi mẫu hồi quy thay vì dịch dòng cơ học, và sai số chuẩn được tính theo cụm quốc gia nhằm phản ánh đúng sự phụ thuộc chuỗi thời gian trong nội bộ từng nước.
      </p>
      <p>
        Ba phát hiện then chốt nổi lên rõ rệt từ Bảng 2 và Hình 3. Thứ nhất, tự quán tính là động lực chính của dữ liệu DDoS hằng ngày: trên toàn bộ các cấu hình chạy qua cả tập A (170 nước), tập C gồm 127 nước phủ đủ mọi ngày (<code>full_cov</code>) và các bản kiểm tra bỏ nhóm năm nước lưu lượng lớn nhất (<code>top5</code> gồm Canada, Trung Quốc, Israel, Malaysia và Mỹ), hệ số <code>&tau;</code> luôn dao động quanh mức <code>{data['tau_min']}</code> đến <code>{data['tau_max']}</code> với mức ý nghĩa thống kê rất cao (<code>p &lt; 10<sup>&minus;11</sup></code>), tự nó giải thích khoảng 21% đến 27% biến thiên nội bộ của chuỗi.
      </p>
      <p>
        Thứ hai, tín hiệu dương của nhóm siêu cường (<code>W2supp_other_geopolitics</code>) ở bước Moran's I không còn duy trì được ý nghĩa thống kê khi bước vào mô hình kiểm soát hai chiều: trên biến chính <code>log_ratio_w</code>, hệ số lan truyền tụt xuống mức không có ý nghĩa ở cả tập A (<code>&eta; = {fmt_vn(geo_a['eta'], 4, True)}</code>, <code>p = {fmt_p(geo_a['eta_p'])}</code>) lẫn tập C (<code>&eta; = {fmt_vn(geo_c['eta'], 4, True)}</code>, <code>p = {fmt_p(geo_c['eta_p'])}</code>), và tiếp tục không có ý nghĩa khi kiểm tra lại bằng biến xếp hạng <code>lr_rank</code> (<code>p = {fmt_p(geo_a_rk['eta_p'])}</code> ở tập A và <code>p = {fmt_p(geo_c_rk['eta_p'])}</code> ở tập C). Nói cách khác, chưa có bằng chứng thống kê cho thấy các nước trong nhóm này truyền nhiễu sang nhau qua ngày hôm sau; tín hiệu quan sát được ở bước đầu nhiều khả năng phản ánh các đợt sóng chung hoặc nhịp tự kéo dài tại từng nước.
      </p>
      <p>
        Phát hiện thứ ba là trong các trục địa chính trị được kiểm tra, trục Nga – Ukraine – Đông Âu (<code>W2_only_east_europe</code>) là nhóm duy nhất duy trì được hệ số lan truyền dương tương đối ổn định sang ngày hôm sau sau khi đã kiểm soát tự quán tính và cú sốc chung. Trên tập A với biến chính <code>log_ratio_w</code>, trục Đông Âu đạt <code>&eta; = {fmt_vn(ee_a['eta'], 4, True)}</code> (<code>p = {fmt_p(ee_a['eta_p'])}</code>), và hệ số này hầu như không đổi khi loại bỏ năm nước lớn nhất <code>top5</code> (<code>&eta; = {fmt_vn(ee_a_nt['eta'], 4, True)}</code>, <code>p = {fmt_p(ee_a_nt['eta_p'])}</code>). Trên tập 127 nước phủ đủ dữ liệu (tập C), ước lượng duy trì độ lớn tương đồng (<code>&eta; = {fmt_vn(ee_c['eta'], 4, True)}</code>, <code>p = {fmt_p(ee_c['eta_p'])}</code>, sát ranh giới 5%). Đáng chú ý, khi thay thế <code>log_ratio_w</code> bằng thước đo xếp hạng phần trăm <code>lr_rank</code> để giảm nhiễu từ những ngày có biên độ quá lớn, tín hiệu lan truyền tại Đông Âu trở nên rõ rệt và có độ chính xác cao hơn trên cả tập A (<code>&eta; = {fmt_vn(ee_a_rk['eta'], 4, True)}</code>, <code>p = {fmt_p(ee_a_rk['eta_p'])}</code>) lẫn tập C (<code>&eta; = {fmt_vn(ee_c_rk['eta'], 4, True)}</code>, <code>p = {fmt_p(ee_c_rk['eta_p'])}</code>). Ngược lại, mạng chính trị gộp chung <code>W2</code> (<code>p = {fmt_p(w2_a['eta_p'])}</code>) và <code>W2'</code> (<code>p = {fmt_p(w2p_a['eta_p'])}</code>) vẫn không có ý nghĩa thống kê. Đối với láng giềng địa lý, ma trận <code>W1</code> toàn cầu chỉ đạt ý nghĩa nhẹ trên tập A (<code>&eta; = {fmt_vn(w1_a['eta'], 4, True)}</code>, <code>p = {fmt_p(w1_a['eta_p'])}</code>) rồi mất ý nghĩa khi thu hẹp về tập C có độ phủ sạch hơn (<code>&eta; = {fmt_vn(w1_c['eta'], 4, True)}</code>, <code>p = {fmt_p(w1_c['eta_p'])}</code>); ngay cả trong mô hình kết hợp <code>W1_N2 + W2</code> trên cùng tập 25/24 nước, dù <code>W1_N2</code> cho thấy hệ số dương trên <code>log_ratio_w</code> (<code>p = {fmt_p(comb_a['eta1_p'])}</code> ở tập A và <code>p = {fmt_p(comb_c['eta1_p'])}</code> ở tập C), hiệu ứng này không còn giữ được ý nghĩa thống kê khi chuyển sang <code>lr_rank</code> (<code>p = {fmt_p(comb_a_rk['eta1_p'])}</code> ở tập A và <code>p = {fmt_p(comb_c_rk['eta1_p'])}</code> ở tập C), cho thấy tín hiệu láng giềng địa lý kém bền vững và nhạy cảm với các giá trị cực đoan hơn so với trục Đông Âu.
      </p>

      <div class="table-block">
        <div class="table-caption">Bảng 2: Kết quả ước lượng mô hình bảng cố định hai chiều (two-way FE) với sai số chuẩn cụm theo quốc gia</div>
        <table>
          <thead>
            <tr>
              <th>Cấu hình mô hình</th>
              <th class="num">Số quan sát</th>
              <th class="num">Quán tính (&tau;)</th>
              <th class="num">Lan truyền (&eta;)</th>
              <th class="num">Sai số chuẩn</th>
              <th class="num">p-value</th>
              <th class="num">R² nội bộ</th>
            </tr>
          </thead>
          <tbody>
            {''.join(panel_trs)}
          </tbody>
        </table>
      </div>

      <figure>
        <img src="{img_b64['fig3_panel_eta_coef.png']}" alt="Biểu đồ hệ số lan truyền eta" />
        <figcaption><strong>Hình 3:</strong> Biểu đồ hệ số lan truyền trễ một ngày <code>&eta;</code> kèm khoảng tin cậy 95% từ sai số chuẩn cụm theo quốc gia qua các cấu hình ma trận <code>W</code>. Điểm tô đặc biểu thị <code>p &lt; 0,05</code>: trong các trục địa chính trị, trục Đông Âu cho thấy tín hiệu dương ổn định nhất qua tập A (<code>p = 0,032</code>), bản bỏ <code>top5</code> (<code>p = 0,033</code>) và sát ngưỡng 5% ở tập C (<code>p = 0,052</code>), trong khi <code>W2</code> gộp chung và nhóm siêu cường đều vắt qua đường 0.</figcaption>
      </figure>

      <figure>
        <img src="{img_b64['fig4_east_europe_timeseries.png']}" alt="Chuỗi thời gian trục Đông Âu so với W1_N2" />
        <figcaption><strong>Hình 4:</strong> Diễn biến chuỗi thời gian trượt trung bình 7 ngày của chỉ số <code>I - E[I]</code> cho trục Đông Âu (đường đỏ) so với láng giềng địa lý <code>W1_N2</code> (đường xanh) từ năm 2022 đến hết năm 2025. Các đợt đồng biến và lan truyền của cụm Đông Âu không trải đều ngẫu nhiên mà tập trung thành những đỉnh rõ nét gắn liền với các giai đoạn leo thang xung đột như cuối tháng 02/2022, đợt tập kích hạ tầng cuối năm 2022 và đợt bùng phát tháng 04/2024.</figcaption>
      </figure>
    </section>

    <section>
      <h2>4. Tổng kết và những lưu ý khi đọc kết quả</h2>
      <p>
        Tổng hợp bằng chứng từ phép kiểm định phân bố không gian theo ngày, phép thử ngẫu nhiên giữ nguyên bậc cho đến mô hình hồi quy bảng cố định hai chiều, bức tranh lan truyền DDoS lớp ứng dụng toàn cầu giai đoạn 2022–2025 hiện lên một cách tương đối nhất quán. Dữ liệu không cho thấy bằng chứng về hiệu ứng lan tỏa đại trà theo mạng lưới chính trị gộp chung, và tín hiệu lây lan theo đường biên giới địa lý thuần túy cũng thiếu ổn định khi chuyển sang biến xếp hạng hoặc tập mẫu phủ đủ. Thay vào đó, biến động DDoS hằng ngày của hầu hết các quốc gia chủ yếu tự duy trì theo quán tính nội tại từ ngày hôm trước (<code>&tau; &approx; 0,46–0,52</code>) hoặc phản ánh các đợt sóng chung toàn cầu — như trường hợp nhóm siêu cường sau khi kiểm soát hiệu ứng cố định hai chiều. Tín hiệu lan truyền có độ trễ sang ngày hôm sau chỉ thể hiện rõ nét và bền vững nhất tại trục xung đột Nga – Ukraine – Đông Âu, nơi các đợt leo thang thực địa đi kèm sự gia tăng đồng bộ qua mạng lưới đối đầu và vành đai tiền tuyến.
      </p>
      <div class="callout">
        <strong>Lưu ý thực tế khi diễn giải và hướng mở rộng:</strong> Khi đọc các kết quả trên, cần ghi nhớ rằng vị trí quốc gia mục tiêu trong bộ dữ liệu Cloudflare Radar L7 được gán theo quốc gia đăng ký thanh toán của khách hàng sử dụng dịch vụ chứ không phải tọa độ vật lý của máy chủ. Do các dịch vụ đám mây và hạ tầng đa quốc gia thường thanh toán tập trung tại một số trung tâm tài chính hoặc công nghệ lớn, cơ chế đo lường này có thể tạo ra độ nhiễu nhất định đối với giả thuyết tiếp giáp địa lý <code>W1</code>. Việc trục Đông Âu vẫn duy trì được tín hiệu lan truyền dương bền vững vượt qua lớp nhiễu thanh toán đó là một chỉ dấu thực nghiệm đáng chú ý; trong các bước mở rộng tiếp theo, kết hợp thêm dữ liệu định tuyến hạ tầng mạng ở cấp độ hệ thống tự trị (ASN) hoặc đối chiếu chéo với các bộ dữ liệu sự cố có gắn tác nhân như DCID sẽ giúp phân tách rõ hơn đâu là hạ tầng bị đánh trực tiếp tại chỗ và đâu là hạ tầng đăng ký thanh toán từ xa.
      </div>
    </section>

    <footer class="doc-footer">
      Báo cáo được tổng hợp tự động bởi <code>generate_pdf_report.py</code> từ <code>moran_out/summary.csv</code>, <code>moran_out/placebo.csv</code> và <code>moran_out/panel_results.csv</code> (cập nhật ngày {html.escape(data['generated_at'])}).
    </footer>
  </main>
</body>
</html>
"""


def find_chromium_browser() -> Path | None:
    """Tìm trình duyệt Microsoft Edge hoặc Google Chrome trên Windows."""
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        candidates.append(str(Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe"))
        candidates.append(str(Path(local_app) / "Microsoft" / "Edge" / "Application" / "msedge.exe"))
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    return None


def export_pdf_from_html(html_text: str, pdf_path: Path) -> str:
    """Chuyển HTML sang PDF bằng Edge/Chrome headless, fallback sang playwright hoặc weasyprint."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        html_file = tmp_path / "report_print.html"
        tmp_pdf = tmp_path / "report_out.pdf"
        html_file.write_text(html_text, encoding="utf-8")
        file_uri = html_file.resolve().as_uri()

        browser = find_chromium_browser()
        if browser is not None:
            user_data_dir = tmp_path / "browser_profile"
            for headless_flag in ("--headless=new", "--headless"):
                if tmp_pdf.exists():
                    tmp_pdf.unlink()
                cmd = [
                    str(browser),
                    headless_flag,
                    "--disable-gpu",
                    "--no-sandbox",
                    "--allow-file-access-from-files",
                    "--no-pdf-header-footer",
                    f"--user-data-dir={user_data_dir}",
                    f"--print-to-pdf={tmp_pdf.resolve()}",
                    file_uri,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if proc.returncode == 0 and tmp_pdf.exists() and tmp_pdf.stat().st_size > 10_000:
                    shutil.move(str(tmp_pdf), str(pdf_path))
                    return f"{browser.name} ({headless_flag})"

        # Fallback 1: playwright
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as p:
                b = p.chromium.launch()
                page = b.new_page()
                page.goto(file_uri, wait_until="networkidle")
                page.pdf(path=str(tmp_pdf), format="A4", print_background=True)
                b.close()
            if tmp_pdf.exists() and tmp_pdf.stat().st_size > 10_000:
                shutil.move(str(tmp_pdf), str(pdf_path))
                return "playwright-chromium"
        except Exception:
            pass

        # Fallback 2: weasyprint
        try:
            from weasyprint import HTML

            HTML(filename=str(html_file)).write_pdf(str(tmp_pdf))
            if tmp_pdf.exists() and tmp_pdf.stat().st_size > 10_000:
                shutil.move(str(tmp_pdf), str(pdf_path))
                return "weasyprint"
        except Exception:
            pass

    raise RuntimeError(
        "Khong tim thay cong cu xuat PDF (Microsoft Edge, Google Chrome, playwright hoac weasyprint)."
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = read_csv_safe(OUT_DIR / "summary.csv")
    placebo_df = read_csv_safe(OUT_DIR / "placebo.csv")
    panel_df = read_csv_safe(OUT_DIR / "panel_results.csv")

    ensure_plots(panel_df)
    data = build_report_data(summary_df, placebo_df, panel_df)
    img_b64 = {name: encode_image_base64(PLOTS_DIR / name) for name in PLOT_FILES}
    html_text = render_print_html(data, img_b64)

    pdf_path = OUT_DIR / "DDOS_Spatial_Report.pdf"
    backend = export_pdf_from_html(html_text, pdf_path)
    size_kb = pdf_path.stat().st_size / 1024.0
    print(f"[OK] Da xuat bao cao PDF ({backend}, {size_kb:.0f} KB): {pdf_path}")


if __name__ == "__main__":
    main()
