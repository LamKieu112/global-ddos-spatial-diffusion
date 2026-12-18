"""Task 2: Moran's I theo ngày (và Moran không gian-thời gian) cho W1 và W2 trên các tập A, B, C.

Chạy:   python moran_daily.py            (đầy đủ: 199 hoán vị, 1000 placebo)
        python moran_daily.py --quick    (thử nhanh: 99 hoán vị, 30 placebo)
Cần:    build_w.py cùng thư mục, balanced_ddos_panel_v2.parquet, w2_pairs_v1.csv, ne_10m_admin_0_countries.geojson
Ra:     moran_out/summary.csv, moran_out/series.csv, moran_out/placebo.csv

Quy ước:
- Mỗi ngày, y được trừ trung bình trên đúng các nút của ma trận W đang dùng (không phải trên 170 nước).
- I = (n / S0) * z'Wz / z'z, S0 = tổng trọng số. Với W row-standardize đủ hàng thì S0 = n. Kỳ vọng dưới H0: -1/(n-1).
- W2_only_<trục> và W2supp_<trục>: tập nút tham chiếu là toàn bộ tập nước (A, B hoặc C), không phải chỉ các nút của trục.
  Nút không có cạnh trong trục đó có hàng bằng 0 nhưng vẫn nằm trong phép trừ trung bình và phép hoán vị.
  Lý do: nếu chỉ lấy các nút của trục, cú sốc chung của cả trục bị phép trừ trung bình triệt tiêu; nếu lấy các nút của W2 chính
  thì cú sốc của một trục kéo trung bình và làm các trục khác trông như có tương quan dương.
  Nhược điểm: tập tham chiếu lớn có nhiều nước nhiễu nên phương sai mẫu lớn và kiểm định mất bớt công suất.
  W2_drop_<trục> thì bỏ hẳn các nút của trục đó.
- p-value một phía từ hoán vị độc lập theo từng ngày: p = (1 + #{I_perm >= I_obs}) / (nperm + 1).
- p của trung bình I qua các ngày (mean_I_p) lấy từ chính các lần hoán vị đó; mạnh hơn tỷ lệ ngày khi tín hiệu mỗi ngày yếu.
- Ngày được tính là "có lan truyền" khi I > 0 và p < 0,05. So với 5% bằng kiểm định nhị thức một phía.
  Các ngày liên tiếp tự tương quan, nên p nhị thức chỉ để tham khảo.
- Moran không gian-thời gian: I_t = z_t' W z_{t-1} / sqrt(z_t'z_t * z_{t-1}'z_{t-1}), t-1 là NGÀY LỊCH liền trước.
  Ngày sau khoảng trống 2023-11-03..05 (tức 2023-11-06) không có t-1 nên bị bỏ.
  p-value của nó dùng phép ghép với một ngày ngẫu nhiên khác (xem moran_days). Thống kê này gộp cả quán tính của từng nước
  lẫn đồng biến cùng ngày, nên I > 0 chưa chứng minh lan truyền; tách hai phần đó là việc của mô hình bảng ở Nhiệm vụ 3.
"""
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest

import build_w as bw

QUICK = "--quick" in sys.argv
NPERM = 99 if QUICK else 199  # p nhỏ nhất = 1/(NPERM+1), phải nhỏ hơn 0,05 thì mới có ngày "có ý nghĩa"
N_PLACEBO = 30 if QUICK else 1000
SEED = 20261215
ALPHA = 0.05
MIN_N = 5     # W2_drop_*: cần ít nhất 5 nút còn lại
MIN_CONN = 3  # W2_only_* và W2supp_*: cần ít nhất 3 nút có cạnh
CORE = ["W1", "W1_N2", "W2", "W2prime"]
SUPP_AXES = ["five_eyes", "other_geopolitics"]
RESP = ("log_ratio_w", "lr_rank")


def moran_days(X, W, rng, lag=False):
    """X: n x T (hàng = nút, cột = ngày lịch, có thể NaN). W: csr n x n đã row-standardize (hàng có thể bằng 0).
    Trả về (chỉ số cột, I, p, p_mean) cho những ngày đủ dữ liệu; p_mean là p của trung bình I qua các ngày (cùng các lần hoán vị).
    lag=False: hoán vị nút trong từng ngày.
    lag=True:  ghép z_t với trường trễ của một NGÀY NGẪU NHIÊN khác. Hoán vị nút sẽ phá cấu trúc cùng ngày (cụm nước cùng tăng)
               và làm thống kê này báo ý nghĩa quá thường xuyên khi chỉ có tương quan cùng ngày."""
    n, T = X.shape
    fac = n / W.sum()
    ok = ~np.isnan(X).any(axis=0)
    use = ok.copy()
    if lag:
        use[0] = False
        use[1:] &= ok[:-1]
    idx = np.flatnonzero(use)
    m = len(idx)
    Z = X[:, idx] - X[:, idx].mean(axis=0)
    ge = np.zeros(m)
    means = np.zeros(NPERM)
    if lag:
        L = X[:, idx - 1]
        L = L - L.mean(axis=0)
        WL = W @ L
        zz, ll = (Z * Z).sum(0), (L * L).sum(0)
        obs = fac * (Z * WL).sum(0) / np.sqrt(zz * ll)
        for k in range(NPERM):
            pi = rng.permutation(m)
            sp = fac * (Z * WL[:, pi]).sum(0) / np.sqrt(zz * ll[pi])
            ge += sp >= obs
            means[k] = sp.mean()
    else:
        den = (Z * Z).sum(0)
        obs = fac * ((W @ Z) * Z).sum(0) / den
        base = np.tile(np.arange(n)[:, None], (1, m))
        for k in range(NPERM):
            perm = rng_permuted(rng, base)
            Zp = np.take_along_axis(Z, perm, axis=0)
            sp = fac * ((W @ Zp) * Zp).sum(0) / den
            ge += sp >= obs
            means[k] = sp.mean()
    return idx, obs, (1 + ge) / (NPERM + 1), (1 + (means >= obs.mean()).sum()) / (NPERM + 1)


def rng_permuted(rng, base):
    return rng.permuted(base, axis=0)  # mỗi cột (mỗi ngày) một hoán vị độc lập


def summarise(I, p, p_mean, n):
    sig = (I > 0) & (p < ALPHA)
    k, m = int(sig.sum()), len(I)
    return {"n_days": m, "mean_I": I.mean(), "E_I": -1 / (n - 1), "frac_sig": k / m, "mean_I_p": p_mean,
            "binom_p": binomtest(k, m, ALPHA, alternative="greater").pvalue}


def axis_csr(ref, sub):
    """Ma trận vô hướng row-standardize trên các nút ref, chỉ với các cạnh của sub. Nút không có cạnh có hàng bằng 0."""
    pos = {c: i for i, c in enumerate(ref)}
    n = len(ref)
    A = sparse.lil_matrix((n, n))
    for a, b in zip(sub["a"], sub["b"]):
        if a in pos and b in pos and a != b:
            A[pos[a], pos[b]] = A[pos[b], pos[a]] = 1
    A = A.tocsr()
    d = np.asarray(A.sum(axis=1)).ravel()
    inv = np.divide(1.0, d, out=np.zeros(n), where=d > 0)
    return sparse.diags(inv) @ A, int((d > 0).sum()), int(A.nnz // 2)


def entry(w=None, ids=None, csr=None, nconn=None, nedges=None):
    if w is not None:
        csr, nconn, nedges = w.sparse.tocsr(), len(ids), sum(w.cardinalities.values()) // 2
        assert list(w.id_order) == list(ids)
    return {"csr": csr, "ids": list(ids), "nconn": nconn, "nedges": nedges, "w": w}


def make_Ws(g, codes, main, supp):
    """Toàn bộ ma trận cần chạy cho một tập nước. Trả về {tên: entry}."""
    Ws = {}
    ref_all = sorted(codes)  # tập tham chiếu cho các bản chạy theo từng trục
    w1, ids1 = bw.build_w1(g, codes)[:2]
    w2, ids2 = bw.build_w2(codes, main)
    w1n2, ids1n2 = bw.build_w1(g, ids2)[:2]  # W1 dựng lại trên đúng các nút của W2
    if ids1n2 != ids2:
        print(f"  cảnh báo: W1_N2 có {len(ids1n2)} nút, W2 có {len(ids2)}; thiếu polygon: {sorted(set(ids2) - set(ids1n2))}")
    w2p, ids2p = bw.w2_minus_w1(w2, w1)
    Ws.update({"W1": entry(w1, ids1), "W1_N2": entry(w1n2, ids1n2), "W2": entry(w2, ids2), "W2prime": entry(w2p, ids2p)})
    for ax in sorted(main["axis"].unique()):
        csr, nconn, ne = axis_csr(ref_all, main[main["axis"] == ax])
        if nconn >= MIN_CONN:
            Ws[f"W2_only_{ax}"] = entry(ids=ref_all, csr=csr, nconn=nconn, nedges=ne)
        wd, idd = bw.build_w2(codes, main[main["axis"] != ax])
        if len(idd) >= MIN_N:
            Ws[f"W2_drop_{ax}"] = entry(wd, idd)
    for ax in SUPP_AXES:
        sub = supp[supp["axis"] == ax]
        csr, nconn, ne = axis_csr(ref_all, sub)
        if nconn >= MIN_CONN:
            Ws[f"W2supp_{ax}"] = entry(ids=ref_all, csr=csr, nconn=nconn, nedges=ne)
    return Ws


def placebo_test(X, w, rng):
    """Trung bình theo ngày của I với W2 thật so với 1000 ma trận giữ nguyên bậc từng nút."""
    ok = ~np.isnan(X).any(axis=0)
    Z = X[:, ok] - X[:, ok].mean(axis=0)
    den = (Z * Z).sum(0)

    def mean_I(Wm):
        return (((Wm @ Z) * Z).sum(0) / den).mean()

    actual = mean_I(w.sparse.tocsr())
    base = {frozenset((i, j)) for i, nb in w.neighbors.items() for j in nb}
    vals, changed, fails = [], [], 0
    for _ in range(N_PLACEBO):
        try:
            wp = bw.placebo_w2(w, seed=int(rng.integers(2**31 - 1)))
        except Exception:
            fails += 1
            continue
        vals.append(mean_I(wp.sparse.tocsr()))
        ep = {frozenset((i, j)) for i, nb in wp.neighbors.items() for j in nb}
        changed.append(1 - len(base & ep) / len(base))
    vals = np.array(vals)
    return {"actual_mean_I": actual, "placebo_mean": vals.mean(), "placebo_sd": vals.std(), "placebo_q95": np.quantile(vals, 0.95),
            "p_emp": (1 + (vals >= actual).sum()) / (1 + len(vals)), "n_ok": len(vals), "n_fail": fails,
            "edges_changed": float(np.mean(changed))}


def main():
    t0 = time.time()
    out = bw.DIR / "moran_out"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    g, sets = bw.load_map(), bw.country_sets()
    pairs = pd.read_csv(bw.DIR / bw.PAIRS_FILE, keep_default_na=False)
    main_pairs, supp_pairs = pairs[pairs["in_main"] == 1], pairs[pairs["in_main"] == 0]

    p = pd.read_parquet(bw.DIR / "balanced_ddos_panel_v2.parquet", columns=["date", "country", *RESP, "top5"])
    p["date"] = pd.to_datetime(p["date"])
    cal = pd.date_range(p["date"].min(), p["date"].max())  # lưới ngày lịch đầy đủ, ngày thiếu thành NaN
    Y = {r: p.pivot(index="date", columns="country", values=r).reindex(cal) for r in RESP}
    top5 = sorted(p.loc[p["top5"], "country"].unique())
    print(f"panel: {len(cal)} ngày lịch, {Y[RESP[0]].shape[1]} nước; top5 = {top5}; NPERM={NPERM}, N_PLACEBO={N_PLACEBO}")

    summary, series, plc = [], [], []
    for sname, scodes in sets.items():
        for variant in ("full", "notop5"):
            codes = [c for c in scodes if variant == "full" or c not in top5]
            Ws = make_Ws(g, codes, main_pairs, supp_pairs)
            for wname, E in Ws.items():
                if variant == "notop5" and wname not in CORE:
                    continue
                ids, Wm = E["ids"], E["csr"]
                for resp in RESP:
                    if resp == "lr_rank" and (variant != "full" or wname not in CORE):
                        continue
                    X = Y[resp][ids].to_numpy().T
                    row = {"set": sname, "variant": variant, "resp": resp, "W": wname, "n_nodes": len(ids),
                           "n_connected": E["nconn"], "n_edges": E["nedges"]}
                    for kind, lag in (("same_day", False), ("space_time", True)):
                        idx, I, pv, pm = moran_days(X, Wm, rng, lag=lag)
                        s = summarise(I, pv, pm, len(ids))
                        row.update({f"{kind}_{k}": v for k, v in s.items()})
                        series.append(pd.DataFrame({"set": sname, "variant": variant, "resp": resp, "W": wname, "kind": kind,
                                                    "date": cal[idx], "I": I, "p": pv}))
                    summary.append(row)
                    print(f"[{sname}/{variant}/{resp}] {wname:<24} n={len(ids):>3}/{E['nconn']:<3}  "
                          f"I̅={row['same_day_mean_I']:+.4f} (p={row['same_day_mean_I_p']:.3f})  sig={row['same_day_frac_sig']:.3f} (p={row['same_day_binom_p']:.3g})  "
                          f"ST I̅={row['space_time_mean_I']:+.4f} (p={row['space_time_mean_I_p']:.3f})  sig={row['space_time_frac_sig']:.3f}  [{time.time() - t0:.0f}s]")
            if variant in ("full", "notop5"):
                for wname in ("W2", "W2prime"):
                    w, ids = Ws[wname]["w"], Ws[wname]["ids"]
                    r = placebo_test(Y["log_ratio_w"][ids].to_numpy().T, w, rng)
                    plc.append({"set": sname, "variant": variant, "W": wname, "n_nodes": len(ids), **r})
                    print(f"[{sname}/{variant}] placebo {wname}: thật {r['actual_mean_I']:+.4f} | placebo {r['placebo_mean']:+.4f} "
                          f"(q95 {r['placebo_q95']:+.4f}) | p_emp={r['p_emp']:.3f} | đổi {r['edges_changed']:.0%} cạnh | lỗi {r['n_fail']}")
            pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
            pd.DataFrame(plc).to_csv(out / "placebo.csv", index=False)
    pd.concat(series).to_csv(out / "series.csv", index=False)
    print(f"xong sau {time.time() - t0:.0f}s, ghi vào {out}")


if __name__ == "__main__":
    main()
