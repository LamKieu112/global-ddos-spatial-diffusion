"""Task 3: Two-Way Fixed Effects spatial-lag panel models & report visualizations.

Chạy:
    C:\\Users\\lelam\\AppData\\Local\\Python\\bin\\python.exe panel_model.py

Cần cùng thư mục:
    - build_w.py
    - balanced_ddos_panel_v2.parquet
    - w2_pairs_v1.csv
    - ne_10m_admin_0_countries.geojson
    - moran_out/summary.csv, moran_out/placebo.csv, moran_out/series.csv

Đầu ra:
    - moran_out/panel_results.csv
    - moran_out/plots/fig1_placebo_dist.png
    - moran_out/plots/fig2_moran_axes_comparison.png
    - moran_out/plots/fig3_panel_eta_coef.png
    - moran_out/plots/fig4_east_europe_timeseries.png
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats

try:
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="paper")
except ImportError:
    sns = None

DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

import build_w as bw  # noqa: E402

bw.DIR = DIR

OUT_DIR = DIR / "moran_out"
PLOTS_DIR = OUT_DIR / "plots"

SEED = 20261215
N_PLACEBO_FIG1 = 1000
RESP_LIST = ("log_ratio_w", "lr_rank")
SETS_TO_RUN = ("A", "C")
VARIANTS_TO_RUN = ("full", "notop5")

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
})


def read_csv_safe(path: Path) -> pd.DataFrame:
    """Read CSV while preserving Namibia's 'NA' ISO-2 code."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def axis_csr(ref_ids: list[str], sub_pairs: pd.DataFrame) -> tuple[sparse.csr_matrix, int, int]:
    """Build undirected row-standardized CSR matrix on ref_ids; unconnected nodes have zero rows."""
    pos = {c: i for i, c in enumerate(ref_ids)}
    n = len(ref_ids)
    adj = sparse.lil_matrix((n, n), dtype=np.float64)
    for a, b in zip(sub_pairs["a"], sub_pairs["b"]):
        if a in pos and b in pos and a != b:
            adj[pos[a], pos[b]] = 1.0
            adj[pos[b], pos[a]] = 1.0
    adj = adj.tocsr()
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros(n, dtype=np.float64), where=deg > 0)
    return sparse.diags(inv) @ adj, int((deg > 0).sum()), int(adj.nnz // 2)


def embed_w_on_ids(w_src: sparse.csr_matrix, src_ids: list[str], target_ids: list[str]) -> sparse.csr_matrix:
    """Embed a smaller spatial weights matrix into a larger ordered node list (zero rows outside src_ids)."""
    pos = {c: i for i, c in enumerate(target_ids)}
    idx_map = [pos[c] for c in src_ids if c in pos]
    keep_src = [i for i, c in enumerate(src_ids) if c in pos]
    if not keep_src:
        return sparse.csr_matrix((len(target_ids), len(target_ids)), dtype=np.float64)
    sub = w_src[keep_src, :][:, keep_src].tocoo()
    mapped_r = [idx_map[r] for r in sub.row]
    mapped_c = [idx_map[c] for c in sub.col]
    mat = sparse.csr_matrix((sub.data, (mapped_r, mapped_c)), shape=(len(target_ids), len(target_ids)))
    row_sum = np.asarray(mat.sum(axis=1)).ravel()
    inv = np.divide(1.0, row_sum, out=np.zeros(len(target_ids), dtype=np.float64), where=row_sum > 0)
    return sparse.diags(inv) @ mat


def build_panel_matrices(g, codes: list[str], main_pairs: pd.DataFrame, supp_pairs: pd.DataFrame) -> dict[str, dict]:
    """Construct all spatial weights matrices required for Task 3."""
    ref_all = sorted(codes)
    w1, ids1 = bw.build_w1(g, codes)[:2]
    w2, ids2 = bw.build_w2(codes, main_pairs)
    w1n2, ids1n2 = bw.build_w1(g, ids2)[:2]
    w2p, ids2p = bw.w2_minus_w1(w2, w1)

    mats: dict[str, dict] = {
        "W1": {"csr": w1.sparse.tocsr(), "ids": ids1, "n_conn": len(ids1), "w": w1},
        "W1_N2": {"csr": w1n2.sparse.tocsr(), "ids": ids1n2, "n_conn": len(ids1n2), "w": w1n2},
        "W2": {"csr": w2.sparse.tocsr(), "ids": ids2, "n_conn": len(ids2), "w": w2},
        "W2prime": {"csr": w2p.sparse.tocsr(), "ids": ids2p, "n_conn": len(ids2p), "w": w2p},
    }

    ee_csr, ee_conn, _ = axis_csr(ref_all, main_pairs[main_pairs["axis"] == "east_europe"])
    if ee_conn > 0:
        mats["W2_only_east_europe"] = {"csr": ee_csr, "ids": ref_all, "n_conn": ee_conn, "w": None}

    geo_csr, geo_conn, _ = axis_csr(ref_all, supp_pairs[supp_pairs["axis"] == "other_geopolitics"])
    if geo_conn > 0:
        mats["W2supp_other_geopolitics"] = {"csr": geo_csr, "ids": ref_all, "n_conn": geo_conn, "w": None}

    return mats


def twfe_demean_unbalanced(
    y: np.ndarray,
    X: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative alternating projections (two-way within transformation) when NaNs exist."""
    valid = (~np.isnan(y)) & (~np.isnan(X).any(axis=-1))
    y_dm = np.where(valid, y, 0.0)
    X_dm = np.where(valid[..., None], X, 0.0)
    cnt_i = valid.sum(axis=0, keepdims=True).clip(min=1)
    cnt_t = valid.sum(axis=1, keepdims=True).clip(min=1)

    for _ in range(max_iter):
        prev_y = y_dm.copy()
        y_dm = np.where(valid, y_dm - y_dm.sum(axis=0, keepdims=True) / cnt_i, 0.0)
        y_dm = np.where(valid, y_dm - y_dm.sum(axis=1, keepdims=True) / cnt_t, 0.0)
        X_dm = np.where(valid[..., None], X_dm - X_dm.sum(axis=0, keepdims=True) / cnt_i[..., None], 0.0)
        X_dm = np.where(valid[..., None], X_dm - X_dm.sum(axis=1, keepdims=True) / cnt_t[..., None], 0.0)
        if np.max(np.abs(y_dm - prev_y)) < tol:
            break
    return y_dm, X_dm


def fit_twfe_clustered(y: np.ndarray, X: np.ndarray) -> dict:
    """Estimate y_it = X_it @ beta + mu_i + delta_t + eps_it with country-clustered SEs.

    Parameters
    ----------
    y : ndarray of shape (T, N)
    X : ndarray of shape (T, N, k)
    """
    T, N, k = X.shape
    valid = (~np.isnan(y)) & (~np.isnan(X).any(axis=-1))
    is_balanced = bool(valid.all())

    if is_balanced:
        y_dm = y - y.mean(axis=0, keepdims=True) - y.mean(axis=1, keepdims=True) + y.mean()
        X_dm = (
            X
            - X.mean(axis=0, keepdims=True)
            - X.mean(axis=1, keepdims=True)
            + X.mean(axis=(0, 1), keepdims=True)
        )
        yv = y_dm.ravel()
        Xv = X_dm.reshape(-1, k)
        y_raw = y.ravel()
        M = T * N
        active_i = np.ones(N, dtype=bool)
        n_t_eff = T
        n_g_eff = N
    else:
        y_dm, X_dm = twfe_demean_unbalanced(y, X)
        mask_flat = valid.ravel()
        yv = y_dm.ravel()[mask_flat]
        Xv = X_dm.reshape(-1, k)[mask_flat]
        y_raw = y.ravel()[mask_flat]
        M = int(mask_flat.sum())
        active_i = valid.any(axis=0)
        n_g_eff = int(active_i.sum())
        n_t_eff = int(valid.any(axis=1).sum())

    XtX = Xv.T @ Xv
    Xty = Xv.T @ yv
    try:
        beta = np.linalg.solve(XtX, Xty)
        bread = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        beta, _, _, _ = np.linalg.lstsq(Xv, yv, rcond=None)
        bread = np.linalg.pinv(XtX)

    u_flat = yv - Xv @ beta
    if is_balanced:
        u_mat = u_flat.reshape(T, N)
    else:
        u_mat = np.zeros((T, N), dtype=np.float64)
        u_mat[valid] = u_flat

    # Country-clustered meat matrix: sum over t within each country i
    scores = (X_dm * u_mat[..., None]).sum(axis=0)[active_i]  # (G, k)
    meat = scores.T @ scores

    G = n_g_eff
    dof_fe = G + n_t_eff - 1
    denom_dof = max(M - k - dof_fe, 1)
    dfc = (G / max(G - 1, 1)) * ((M - 1.0) / denom_dof)
    vcov = dfc * (bread @ meat @ bread)

    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    t_stat = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    df_cluster = max(G - 1, 1)
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=df_cluster)
    t_crit = float(stats.t.ppf(0.975, df=df_cluster))
    ci_low = beta - t_crit * se
    ci_high = beta + t_crit * se

    rss = float(np.dot(u_flat, u_flat))
    tss_within = float(np.dot(yv, yv))
    y_centered = y_raw - y_raw.mean()
    tss_total = float(np.dot(y_centered, y_centered))

    return {
        "beta": beta,
        "se": se,
        "t_stat": t_stat,
        "p_val": p_val,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "r2_within": 1.0 - rss / tss_within if tss_within > 0 else np.nan,
        "r2_total": 1.0 - rss / tss_total if tss_total > 0 else np.nan,
        "n_obs": M,
        "n_days": n_t_eff,
        "n_nodes": G,
    }


def prepare_calendar_lag_arrays(
    Y_cal_df: pd.DataFrame,
    ids: list[str],
    w_list: list[sparse.csr_matrix],
) -> tuple[np.ndarray, np.ndarray]:
    """Align y_t with strict calendar lag y_{t-1} (date - 1 day) and spatial lags (W @ y_{t-1}).

    Days without an observed calendar predecessor (day 0 and 2023-11-06 after the 3-day gap)
    have NaN in Y_prev and are excluded cleanly.
    """
    sub = Y_cal_df[ids]
    cal_idx = sub.index
    assert (cal_idx[1:] - cal_idx[:-1] == pd.Timedelta(days=1)).all(), "Calendar index must be strictly daily!"

    Y_mat = sub.to_numpy(dtype=np.float64)  # (T_cal, N)
    Y_curr = Y_mat[1:]
    Y_prev = Y_mat[:-1]

    valid_days = (~np.isnan(Y_curr).any(axis=1)) & (~np.isnan(Y_prev).any(axis=1))
    kept_dates = cal_idx[1:][valid_days]
    assert pd.Timestamp("2023-11-06") not in kept_dates, "Post-gap day 2023-11-06 must not have lag t-1!"

    y = Y_curr[valid_days]      # (T_valid, N)
    y_lag = Y_prev[valid_days]  # (T_valid, N)
    cols = [y_lag]
    for W_csr in w_list:
        wy_lag = W_csr.dot(y_lag.T).T
        cols.append(wy_lag)
    X = np.stack(cols, axis=-1)  # (T_valid, N, 1 + len(w_list))
    return y, X


def run_panel_regressions() -> pd.DataFrame:
    """Run all Task 3 TWFE specifications across sets A & C, variants full & notop5, and both responses."""
    t0 = time.time()
    g = bw.load_map()
    sets = bw.country_sets()
    pairs = read_csv_safe(DIR / bw.PAIRS_FILE)
    main_pairs = pairs[pairs["in_main"] == 1]
    supp_pairs = pairs[pairs["in_main"] == 0]

    p = pd.read_parquet(
        DIR / "balanced_ddos_panel_v2.parquet",
        columns=["date", "country", *RESP_LIST, "top5"],
    )
    p["date"] = pd.to_datetime(p["date"])
    cal = pd.date_range(p["date"].min(), p["date"].max(), freq="D")
    Y_cal = {r: p.pivot(index="date", columns="country", values=r).reindex(cal) for r in RESP_LIST}
    top5 = sorted(p.loc[p["top5"], "country"].unique())
    print(f"Panel: {len(cal)} ngay lich ({cal.min().date()} -> {cal.max().date()}), top5={top5}")

    rows = []
    for sname in SETS_TO_RUN:
        scodes = sets[sname]
        for variant in VARIANTS_TO_RUN:
            codes = [c for c in scodes if variant == "full" or c not in top5]
            mats = build_panel_matrices(g, codes, main_pairs, supp_pairs)

            # Single-W models
            single_order = [
                "W1",
                "W1_N2",
                "W2",
                "W2prime",
                "W2_only_east_europe",
                "W2supp_other_geopolitics",
            ]
            for resp in RESP_LIST:
                for wname in single_order:
                    if wname not in mats:
                        continue
                    E = mats[wname]
                    y, X = prepare_calendar_lag_arrays(Y_cal[resp], E["ids"], [E["csr"]])
                    res = fit_twfe_clustered(y, X)
                    rows.append({
                        "set": sname,
                        "variant": variant,
                        "resp": resp,
                        "model": wname,
                        "model_type": "single",
                        "n_nodes": res["n_nodes"],
                        "n_connected": E["n_conn"],
                        "n_days": res["n_days"],
                        "n_obs": res["n_obs"],
                        "tau": res["beta"][0],
                        "tau_se": res["se"][0],
                        "tau_p": res["p_val"][0],
                        "eta": res["beta"][1],
                        "eta_se": res["se"][1],
                        "eta_p": res["p_val"][1],
                        "eta_ci_low": res["ci_low"][1],
                        "eta_ci_high": res["ci_high"][1],
                        "eta1_w1": np.nan,
                        "eta1_se": np.nan,
                        "eta1_p": np.nan,
                        "eta1_ci_low": np.nan,
                        "eta1_ci_high": np.nan,
                        "eta2_w2": np.nan,
                        "eta2_se": np.nan,
                        "eta2_p": np.nan,
                        "eta2_ci_low": np.nan,
                        "eta2_ci_high": np.nan,
                        "r2_within": res["r2_within"],
                        "r2_total": res["r2_total"],
                    })

                # Combined model 1: W1_N2 + W2 on the exact same W2 node subset
                ids_w2 = mats["W2"]["ids"]
                if mats["W1_N2"]["ids"] == ids_w2:
                    y, X = prepare_calendar_lag_arrays(
                        Y_cal[resp], ids_w2, [mats["W1_N2"]["csr"], mats["W2"]["csr"]]
                    )
                    res = fit_twfe_clustered(y, X)
                    rows.append({
                        "set": sname,
                        "variant": variant,
                        "resp": resp,
                        "model": "W1_N2+W2",
                        "model_type": "combined",
                        "n_nodes": res["n_nodes"],
                        "n_connected": len(ids_w2),
                        "n_days": res["n_days"],
                        "n_obs": res["n_obs"],
                        "tau": res["beta"][0],
                        "tau_se": res["se"][0],
                        "tau_p": res["p_val"][0],
                        "eta": np.nan,
                        "eta_se": np.nan,
                        "eta_p": np.nan,
                        "eta_ci_low": np.nan,
                        "eta_ci_high": np.nan,
                        "eta1_w1": res["beta"][1],
                        "eta1_se": res["se"][1],
                        "eta1_p": res["p_val"][1],
                        "eta1_ci_low": res["ci_low"][1],
                        "eta1_ci_high": res["ci_high"][1],
                        "eta2_w2": res["beta"][2],
                        "eta2_se": res["se"][2],
                        "eta2_p": res["p_val"][2],
                        "eta2_ci_low": res["ci_low"][2],
                        "eta2_ci_high": res["ci_high"][2],
                        "r2_within": res["r2_within"],
                        "r2_total": res["r2_total"],
                    })

                # Combined model 2: full W1 + W2 embedded on all W1 nodes (zero rows outside W2)
                ids_w1 = mats["W1"]["ids"]
                w2_emb = embed_w_on_ids(mats["W2"]["csr"], ids_w2, ids_w1)
                y, X = prepare_calendar_lag_arrays(
                    Y_cal[resp], ids_w1, [mats["W1"]["csr"], w2_emb]
                )
                res = fit_twfe_clustered(y, X)
                rows.append({
                    "set": sname,
                    "variant": variant,
                    "resp": resp,
                    "model": "W1+W2",
                    "model_type": "combined",
                    "n_nodes": res["n_nodes"],
                    "n_connected": len(set(ids_w1) & set(ids_w2)),
                    "n_days": res["n_days"],
                    "n_obs": res["n_obs"],
                    "tau": res["beta"][0],
                    "tau_se": res["se"][0],
                    "tau_p": res["p_val"][0],
                    "eta": np.nan,
                    "eta_se": np.nan,
                    "eta_p": np.nan,
                    "eta_ci_low": np.nan,
                    "eta_ci_high": np.nan,
                    "eta1_w1": res["beta"][1],
                    "eta1_se": res["se"][1],
                    "eta1_p": res["p_val"][1],
                    "eta1_ci_low": res["ci_low"][1],
                    "eta1_ci_high": res["ci_high"][1],
                    "eta2_w2": res["beta"][2],
                    "eta2_se": res["se"][2],
                    "eta2_p": res["p_val"][2],
                    "eta2_ci_low": res["ci_low"][2],
                    "eta2_ci_high": res["ci_high"][2],
                    "r2_within": res["r2_within"],
                    "r2_total": res["r2_total"],
                })

    df_res = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(OUT_DIR / "panel_results.csv", index=False)
    print(f"Da luu {len(df_res)} dong ket qua vao {OUT_DIR / 'panel_results.csv'} ({time.time() - t0:.1f}s)")
    return df_res


def print_summary(df_res: pd.DataFrame) -> None:
    """Print concise summary tables of panel regression results to terminal."""
    print("\n=== TOM TAT MO HINH BANG TWFE (log_ratio_w, Cluster SE theo quoc gia) ===")
    sub = df_res[df_res["resp"] == "log_ratio_w"]
    for _, r in sub.iterrows():
        tag = f"[{r['set']}/{r['variant']}] {r['model']:<25}"
        if r["model_type"] == "single":
            sig = "*" if r["eta_p"] < 0.05 else " "
            print(
                f"{tag} N={int(r['n_nodes']):>3} obs={int(r['n_obs']):>6} | "
                f"tau={r['tau']:+.4f} ({r['tau_se']:.4f}) | "
                f"eta={r['eta']:+.4f} ({r['eta_se']:.4f}, p={r['eta_p']:.4f}){sig} | "
                f"R2w={r['r2_within']:.4f}"
            )
        else:
            s1 = "*" if r["eta1_p"] < 0.05 else " "
            s2 = "*" if r["eta2_p"] < 0.05 else " "
            print(
                f"{tag} N={int(r['n_nodes']):>3} obs={int(r['n_obs']):>6} | "
                f"tau={r['tau']:+.4f} | "
                f"eta1(W1)={r['eta1_w1']:+.4f} (p={r['eta1_p']:.4f}){s1} | "
                f"eta2(W2)={r['eta2_w2']:+.4f} (p={r['eta2_p']:.4f}){s2} | "
                f"R2w={r['r2_within']:.4f}"
            )


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_fig1_placebo_dist() -> None:
    """Fig 1: Placebo distribution (1000 degree-preserving swaps) on Set A for W2 & W2prime."""
    plc_df = read_csv_safe(OUT_DIR / "placebo.csv")
    plc_a = plc_df[(plc_df["set"] == "A") & (plc_df["variant"] == "full")].set_index("W")

    g = bw.load_map()
    codes_a = bw.country_sets()["A"]
    pairs = read_csv_safe(DIR / bw.PAIRS_FILE)
    main_pairs = pairs[pairs["in_main"] == 1]

    w1, _ = bw.build_w1(g, codes_a)[:2]
    w2, ids2 = bw.build_w2(codes_a, main_pairs)
    w2p, ids2p = bw.w2_minus_w1(w2, w1)

    p = pd.read_parquet(DIR / "balanced_ddos_panel_v2.parquet", columns=["date", "country", "log_ratio_w"])
    p["date"] = pd.to_datetime(p["date"])
    cal = pd.date_range(p["date"].min(), p["date"].max(), freq="D")
    Y_piv = p.pivot(index="date", columns="country", values="log_ratio_w").reindex(cal)

    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=False)

    specs = [
        ("W2", w2, ids2, "W2 (25 nuoc, 40 canh)"),
        ("W2prime", w2p, ids2p, "W2' = W2 \\ W1 (23 nuoc, 21 canh)"),
    ]

    for ax, (wname, w_obj, ids, title) in zip(axes, specs):
        X = Y_piv[ids].to_numpy(dtype=np.float64).T
        ok = ~np.isnan(X).any(axis=0)
        Z = X[:, ok] - X[:, ok].mean(axis=0)
        den = (Z * Z).sum(axis=0)

        vals = []
        for _ in range(N_PLACEBO_FIG1):
            try:
                wp = bw.placebo_w2(w_obj, seed=int(rng.integers(2**31 - 1)))
                Wm = wp.sparse.tocsr()
                vals.append((((Wm @ Z) * Z).sum(axis=0) / den).mean())
            except Exception:
                continue
        vals = np.asarray(vals)

        row = plc_a.loc[wname]
        actual = float(row["actual_mean_I"])
        q95 = float(row["placebo_q95"])
        p_mean = float(row["placebo_mean"])
        p_emp = float(row["p_emp"])

        ax.hist(vals, bins=34, density=True, color="#6baed6", edgecolor="white", alpha=0.65, label="1.000 mang gia (placebo)")
        kde_x = np.linspace(min(vals.min(), actual) - 0.004, max(vals.max(), q95) + 0.004, 300)
        kde = stats.gaussian_kde(vals)
        ax.plot(kde_x, kde(kde_x), color="#08519c", lw=1.8, label="KDE placebo")

        ax.axvline(p_mean, color="#636363", ls=":", lw=1.4, label=f"TB placebo ({p_mean:+.4f})")
        ax.axvline(q95, color="#2ca25f", ls="--", lw=1.9, label=f"Nguong 95% ({q95:+.4f})")
        ax.axvline(actual, color="#d62728", ls="-", lw=2.3, label=f"Thuc te ({actual:+.4f})")

        ax.set_title(f"{title}\np_emp = {p_emp:.3f}")
        ax.set_xlabel("Trung binh Moran's I theo ngay (log_ratio_w)")
        ax.set_ylabel("Mat do (Density)")
        ax.margins(y=0.22)
        ax.legend(loc="upper left", frameon=True, framealpha=0.92)
        ax.set_xlim(kde_x[0], kde_x[-1])

    fig.suptitle(
        "Hinh 1: Mang chinh tri gop chung khong vuot troi 1.000 mang ngau nhien giu nguyen bac (Tap A)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig1_placebo_dist.png", bbox_inches="tight")
    plt.close(fig)


def newey_west_se(x: np.ndarray) -> float:
    """Compute Newey-West HAC standard error of the sample mean for a 1D time series."""
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    T = len(x)
    if T < 5:
        return np.nan
    d = x - x.mean()
    lag = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))
    gamma0 = np.dot(d, d) / T
    lrv = gamma0
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        gamma_k = np.dot(d[k:], d[:-k]) / T
        lrv += 2.0 * w * gamma_k
    return float(np.sqrt(max(lrv, 0.0) / T))


def plot_fig2_moran_axes_comparison() -> None:
    """Fig 2: Dot-and-CI comparison of same-day vs space-time excess Moran's I across W matrices."""
    sum_df = read_csv_safe(OUT_DIR / "summary.csv")
    ser_df = read_csv_safe(OUT_DIR / "series.csv")

    sub = sum_df[(sum_df["set"] == "A") & (sum_df["variant"] == "full") & (sum_df["resp"] == "log_ratio_w")].copy()
    ser_sub = ser_df[(ser_df["set"] == "A") & (ser_df["variant"] == "full") & (ser_df["resp"] == "log_ratio_w")]

    keep_ws = [
        "W2_only_east_europe",
        "W2supp_other_geopolitics",
        "W1_N2",
        "W1",
        "W2_only_eu_core",
        "W2supp_five_eyes",
        "W2_only_asia_pacific",
        "W2",
        "W2prime",
        "W2_only_israel_adversaries",
    ]
    sub = sub[sub["W"].isin(keep_ws)].copy()
    order_map = {w: i for i, w in enumerate(reversed(keep_ws))}
    sub["ord"] = sub["W"].map(order_map)
    sub = sub.sort_values("ord").reset_index(drop=True)

    label_map = {
        "W2_only_east_europe": "W2 Dong Au (11/170)",
        "W2supp_other_geopolitics": "W2supp Sieu cuong (6/170)",
        "W1_N2": "W1_N2 Dia ly tren W2 (25)",
        "W1": "W1 Dia ly toan cau (167)",
        "W2_only_eu_core": "W2 EU Core (6/170)",
        "W2supp_five_eyes": "W2supp Five Eyes (5/170)",
        "W2_only_asia_pacific": "W2 Thai Binh Duong (5/170)",
        "W2": "W2 Gop chung (25)",
        "W2prime": "W2' Bo canh W1 (23)",
        "W2_only_israel_adversaries": "W2 Israel & doi thu (3/170)",
    }

    hac_se = {}
    for wname in sub["W"]:
        for kind in ("same_day", "space_time"):
            vals = ser_sub[(ser_sub["W"] == wname) & (ser_sub["kind"] == kind)]["I"].to_numpy(dtype=np.float64)
            hac_se[(wname, kind)] = newey_west_se(vals)

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.2), sharey=True)
    y_pos = np.arange(len(sub))

    panels = [
        ("same_day", "Cung ngay (Same-day): I_bar - E[I]"),
        ("space_time", "Tre 1 ngay (Space-time): I_bar - E[I]"),
    ]

    for ax, (kind, title) in zip(axes, panels):
        mean_col = f"{kind}_mean_I"
        ei_col = f"{kind}_E_I"
        p_col = f"{kind}_mean_I_p"

        excess = sub[mean_col].to_numpy(dtype=np.float64) - sub[ei_col].to_numpy(dtype=np.float64)
        ses = np.array([hac_se[(w, kind)] for w in sub["W"]], dtype=np.float64)
        ci = 1.96 * ses

        both_sig = (sub["same_day_mean_I_p"] < 0.05) & (sub["space_time_mean_I_p"] < 0.05)
        panel_sig = sub[p_col] < 0.05

        colors = []
        for b, s in zip(both_sig, panel_sig):
            if b:
                colors.append("#d62728")  # highlighted red: significant both same-day & space-time
            elif s:
                colors.append("#1f77b4")  # blue: significant in this panel only
            else:
                colors.append("#8c8c8c")  # grey: non-significant

        ax.axvline(0.0, color="#333333", ls="--", lw=1.2)
        for i in range(len(sub)):
            ax.errorbar(
                excess[i],
                y_pos[i],
                xerr=ci[i],
                fmt="o",
                color=colors[i],
                ecolor=colors[i],
                elinewidth=1.8,
                capsize=3.5,
                markersize=7.5 if both_sig.iloc[i] else 6.0,
                zorder=3,
            )
            pval = float(sub[p_col].iloc[i])
            raw_i = float(sub[mean_col].iloc[i])
            txt_x = excess[i] + ci[i] + 0.0025
            ax.text(
                txt_x,
                y_pos[i],
                f"I={raw_i:+.3f} (p={pval:.3f})",
                va="center",
                ha="left",
                fontsize=7.8,
                color=colors[i],
                fontweight="bold" if both_sig.iloc[i] else "normal",
            )

        ax.set_title(title)
        ax.set_xlabel("Do lech Moran's I so voi ky vong H0: I_bar - E[I] (95% CI HAC)")
        min_lo = float(np.min(excess - ci))
        max_hi = float(np.max(excess + ci))
        span = max(max_hi - min_lo, 1e-3)
        ax.set_xlim(min_lo - 0.06 * span, max_hi + 0.36 * span)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([label_map.get(w, w) for w in sub["W"]])

    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker="o", color="#d62728", lw=1.8, label="p < 0.05 ca cung ngay & tre 1 ngay (Dong Au, Sieu cuong)"),
        Line2D([0], [0], marker="o", color="#1f77b4", lw=1.8, label="p < 0.05 rieng panel nay"),
        Line2D([0], [0], marker="o", color="#8c8c8c", lw=1.8, label="p >= 0.05 (khong co y nghia)"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), frameon=True)
    fig.suptitle(
        "Hinh 2: So sanh tin hieu Moran's I theo truc mang luoi (Tap A, log_ratio_w)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(PLOTS_DIR / "fig2_moran_axes_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_panel_eta_coef(df_res: pd.DataFrame) -> None:
    """Fig 3: Forest plot of spatial-lag coefficient eta (with 95% country-clustered CI)."""
    sub = df_res[df_res["resp"] == "log_ratio_w"].copy()

    # Build unified tidy entries for forest plot
    entries = []
    model_specs = [
        ("W1", "single", "W1 (Dia ly toan cau)"),
        ("W1_N2", "single", "W1_N2 (Dia ly tren tap W2)"),
        ("W2", "single", "W2 (Chinh tri gop chung)"),
        ("W2prime", "single", "W2' = W2 \\ W1"),
        ("W2_only_east_europe", "single", "W2 Dong Au (11 nuoc)"),
        ("W2supp_other_geopolitics", "single", "W2supp Sieu cuong (6 nuoc)"),
        ("W1_N2+W2", "eta1", "Ket hop W1_N2+W2: eta1 (W1_N2)"),
        ("W1_N2+W2", "eta2", "Ket hop W1_N2+W2: eta2 (W2)"),
        ("W1+W2", "eta1", "Ket hop W1+W2: eta1 (W1)"),
        ("W1+W2", "eta2", "Ket hop W1+W2: eta2 (W2)"),
    ]

    series_defs = [
        ("A", "full", "Tap A (full)", "#1f77b4", "o", +0.18),
        ("C", "full", "Tap C (full_cov)", "#ff7f0e", "s", 0.0),
        ("A", "notop5", "Tap A (bo top5)", "#2ca02c", "^", -0.18),
    ]

    for idx_m, (mname, etype, mlabel) in enumerate(reversed(model_specs)):
        for sname, var, slabel, col, marker, offset in series_defs:
            if var == "notop5" and mname not in ("W1", "W1_N2", "W2", "W2_only_east_europe", "W1_N2+W2"):
                continue
            r = sub[(sub["set"] == sname) & (sub["variant"] == var) & (sub["model"] == mname)]
            if r.empty:
                continue
            row = r.iloc[0]
            if etype == "single":
                est, lo, hi, pv = row["eta"], row["eta_ci_low"], row["eta_ci_high"], row["eta_p"]
            elif etype == "eta1":
                est, lo, hi, pv = row["eta1_w1"], row["eta1_ci_low"], row["eta1_ci_high"], row["eta1_p"]
            else:
                est, lo, hi, pv = row["eta2_w2"], row["eta2_ci_low"], row["eta2_ci_high"], row["eta2_p"]
            entries.append({
                "y_base": idx_m,
                "y": idx_m + offset,
                "mlabel": mlabel,
                "slabel": slabel,
                "col": col,
                "marker": marker,
                "est": float(est),
                "lo": float(lo),
                "hi": float(hi),
                "p": float(pv),
            })

    edf = pd.DataFrame(entries)
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    ax.axvline(0.0, color="#333333", ls="--", lw=1.2)

    for idx_m in range(len(model_specs)):
        if idx_m % 2 == 0:
            ax.axhspan(idx_m - 0.45, idx_m + 0.45, color="#f5f5f5", zorder=0)

    seen_labels = set()
    for _, r in edf.iterrows():
        sig = r["p"] < 0.05
        lbl = r["slabel"] if r["slabel"] not in seen_labels else None
        if lbl is not None:
            seen_labels.add(r["slabel"])
        ax.errorbar(
            r["est"],
            r["y"],
            xerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]],
            fmt=r["marker"],
            color=r["col"],
            ecolor=r["col"],
            mfc=r["col"] if sig else "white",
            mec=r["col"],
            mew=1.5,
            elinewidth=1.6,
            capsize=3.0,
            markersize=6.5,
            label=lbl,
            zorder=3,
        )
        if r["slabel"] == "Tap A (full)":
            star = "*" if sig else ""
            ax.text(
                r["hi"] + 0.004,
                r["y"],
                f"{r['est']:+.3f} (p={r['p']:.3f}){star}",
                va="center",
                ha="left",
                fontsize=7.8,
                color=r["col"],
                fontweight="bold" if sig else "normal",
            )

    yticks = list(range(len(model_specs)))
    ylabels = [m[2] for m in reversed(model_specs)]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_ylim(-0.6, len(model_specs) - 0.4)

    lo_min = float(edf["lo"].min())
    hi_max = float(edf["hi"].max())
    span = max(hi_max - lo_min, 1e-3)
    ax.set_xlim(lo_min - 0.08 * span, hi_max + 0.34 * span)

    ax.set_xlabel("He so lan truyen tre 1 ngay eta (95% CI, Clustered SE theo quoc gia; marker dac = p < 0.05)")
    ax.set_title(
        "Hinh 3: Forest plot he so lan truyen eta qua cac cau hinh W (TWFE Country + Day FE, log_ratio_w)",
        fontsize=11.8,
        fontweight="bold",
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.94)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig3_panel_eta_coef.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_east_europe_timeseries() -> None:
    """Fig 4: 7-day rolling Moran's I time series for W2_only_east_europe vs W1_N2 (2022-2025)."""
    sum_df = read_csv_safe(OUT_DIR / "summary.csv")
    ser_df = read_csv_safe(OUT_DIR / "series.csv")

    ser = ser_df[
        (ser_df["set"] == "A")
        & (ser_df["variant"] == "full")
        & (ser_df["resp"] == "log_ratio_w")
        & (ser_df["W"].isin(["W2_only_east_europe", "W1_N2"]))
    ].copy()
    ser["date"] = pd.to_datetime(ser["date"])

    ei_lookup = (
        sum_df[(sum_df["set"] == "A") & (sum_df["variant"] == "full") & (sum_df["resp"] == "log_ratio_w")]
        .set_index("W")[["same_day_E_I", "space_time_E_I"]]
    )

    cal = pd.date_range(ser["date"].min(), ser["date"].max(), freq="D")
    fig, axes = plt.subplots(2, 1, figsize=(13.6, 7.6), sharex=True)

    series_meta = [
        ("W2_only_east_europe", "W2 Dong Au (11 nuoc, 19 canh)", "#d62728", 2.0),
        ("W1_N2", "W1_N2 Dia ly tren tap W2 (25 nuoc)", "#1f77b4", 1.5),
    ]
    panel_meta = [
        ("same_day", "same_day_E_I", "Same-day: I - E[I] (TB 7 ngay)"),
        ("space_time", "space_time_E_I", "Space-time: I - E[I] (TB 7 ngay)"),
    ]

    gap_start, gap_end = pd.Timestamp("2023-11-03"), pd.Timestamp("2023-11-06")

    for ax, (kind, ei_col, ylabel) in zip(axes, panel_meta):
        ax.axhline(0.0, color="#444444", ls="--", lw=1.0)
        ax.axvspan(gap_start, gap_end, color="#e0e0e0", alpha=0.8, label="Khuyet du lieu (2023-11-03..05)" if kind == "same_day" else None)
        ax.margins(y=0.20)

        ee_roll_peak = None
        for wname, label, col, lw in series_meta:
            sub = ser[(ser["W"] == wname) & (ser["kind"] == kind)].set_index("date")["I"].reindex(cal)
            excess = sub - float(ei_lookup.loc[wname, ei_col])
            roll = excess.rolling(7, min_periods=4).mean()
            # Break line cleanly across missing-data gap
            roll.loc[gap_start:gap_end] = np.nan
            ax.plot(roll.index, roll.values, color=col, lw=lw, label=label, alpha=0.92)
            if wname == "W2_only_east_europe":
                # Identify top empirical peak from 2024 onward
                late = roll.loc["2024-01-01":]
                if late.notna().any():
                    pk_dt = late.idxmax()
                    ee_roll_peak = (pk_dt, float(late.loc[pk_dt]))

        # Key historical milestones (2022-2025)
        milestones = [
            (pd.Timestamp("2022-02-24"), pd.Timestamp("2022-04-08"), "24/02/2022\nChien su Ukraine", 0.94),
            (pd.Timestamp("2022-10-10"), pd.Timestamp("2022-10-18"), "10/2022\nTap kich ha tang", 0.82),
        ]
        for dt, dt_txt, txt, yfrac in milestones:
            ax.axvline(dt, color="#555555", ls=":", lw=1.2)
            if kind == "same_day":
                ylim = ax.get_ylim()
                ax.text(
                    dt_txt,
                    ylim[0] + yfrac * (ylim[1] - ylim[0]),
                    txt,
                    fontsize=8.0,
                    color="#333333",
                    va="top",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.88),
                )

        if ee_roll_peak is not None:
            pk_dt, pk_val = ee_roll_peak
            ylim = ax.get_ylim()
            y_text = pk_val - 0.16 * (ylim[1] - ylim[0])
            ax.scatter([pk_dt], [pk_val], color="#d62728", s=36, zorder=5)
            ax.annotate(
                f"Dinh 2024-25:\n{pk_dt.strftime('%Y-%m-%d')} ({pk_val:+.3f})",
                xy=(pk_dt, pk_val),
                xytext=(pk_dt - pd.Timedelta(days=130), y_text),
                fontsize=8.0,
                color="#99000d",
                arrowprops=dict(arrowstyle="->", color="#99000d", lw=1.0),
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fcae91", alpha=0.92),
            )

        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=30, ha="right")
    axes[1].set_xlabel("Ngay (2022-01-29 den 2025-12-31)")

    fig.suptitle(
        "Hinh 4: Dien bien chuoi thoi gian Moran's I cua truc Dong Au so voi Dia ly W1_N2 (Tap A, log_ratio_w)",
        fontsize=12.2,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(PLOTS_DIR / "fig4_east_europe_timeseries.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df_res = run_panel_regressions()
    print_summary(df_res)

    print("\nDang ve 4 bieu do vao", PLOTS_DIR)
    plot_fig1_placebo_dist()
    print("  [OK] fig1_placebo_dist.png")
    plot_fig2_moran_axes_comparison()
    print("  [OK] fig2_moran_axes_comparison.png")
    plot_fig3_panel_eta_coef(df_res)
    print("  [OK] fig3_panel_eta_coef.png")
    plot_fig4_east_europe_timeseries()
    print("  [OK] fig4_east_europe_timeseries.png")
    print("Hoan tat.")


if __name__ == "__main__":
    main()
