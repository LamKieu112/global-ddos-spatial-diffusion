"""Rebuild balanced_ddos_panel from the raw CSV: full 28-day baseline + robustness columns.
Usage: python fix_panel.py [folder]   (default folder = ddos_area)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\lelam\Downloads\ddos_area")
FLOOR, WIN, MIN_P = 1e-6, 28, 25  # MIN_P: baseline needs >=25 of the 28 previous days (tolerates the 3-day gap)

old = pd.read_parquet(DIR / "balanced_ddos_panel.parquet")
old["date"] = pd.to_datetime(old["date"])
countries = sorted(old["country"].unique())
assert len(countries) == 170

# --- load raw on a calendar grid (fix 3: grid first, window after) ---
raw = pd.read_csv(DIR / "cloudflare_l7_target_share_all.csv", keep_default_na=False, parse_dates=["date"])
raw["target_share_pct"] = pd.to_numeric(raw["target_share_pct"], errors="coerce")
wide = raw.pivot(index="date", columns="country", values="target_share_pct")  # raises on duplicate rows
wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max()), columns=countries)
wide = wide.rename_axis(index="date", columns="country")
missing = wide.index.difference(raw["date"].unique())
print("raw range:", wide.index[0].date(), "to", wide.index[-1].date(), "| days missing (kept NaN, not floor-filled):", [d.date() for d in missing])

full_cov = (wide.drop(index=missing) > 0).all()  # present on every available day
print("countries present on every available day:", full_cov.sum(), "(handoff says 127)")

share = wide.where(wide > 0, FLOOR)  # absent or 0 -> floor (same rule as before)
share.loc[missing] = np.nan  # a day that was never downloaded is not an "absent" day
base = share.shift(1).rolling(WIN, min_periods=MIN_P).median()  # the 28 previous calendar days


def tall(w, name):
    return w.reset_index().melt("date", var_name="country", value_name=name)


df = tall(share, "share_val").merge(tall(base, "baseline_28d"), on=["date", "country"])
df = df.dropna(subset=["share_val", "baseline_28d"])  # drops the missing days
df = df[df["date"] >= wide.index[0] + pd.Timedelta(days=WIN)]  # burn-in: first 28 calendar days
assert (df.groupby("date").size() == 170).all()

# self-check against the old parquet
m = df.merge(old, on=["date", "country"], suffixes=("", "_old"))
assert np.allclose(m["share_val"], m["share_val_old"]), "share_val differs from old parquet"
print("max |baseline new - old| on overlapping days:", (m["baseline_28d"] - m["baseline_28d_old"]).abs().max())

df["ratio_to_baseline"] = df["share_val"] / df["baseline_28d"]
df["log_ratio"] = np.log(df["ratio_to_baseline"])

# --- fix 1: closure ---
df["log_ratio_c"] = df["log_ratio"] - df.groupby("date")["log_ratio"].transform("mean")  # daily centering (CLR of the ratio)
top5 = df.groupby("country")["share_val"].mean().nlargest(5).index
df["top5"] = df["country"].isin(top5)  # robustness: rerun without these
print("top5 by mean share:", list(top5))

# --- fix 2: floor / rounding outliers ---
lo, hi = df["log_ratio"].quantile([0.01, 0.99])  # 1%/99% is a choice, change if needed
df["log_ratio_w"] = df["log_ratio"].clip(lo, hi)
df["lr_rank"] = df.groupby("date")["log_ratio"].rank(pct=True)
df["full_cov"] = df["country"].map(full_cov)
pos = df.loc[df["share_val"] > FLOOR, "share_val"]
print(f"rows at floor: {(df['share_val'] <= FLOOR).mean():.2%} | min positive share: {pos.min()} | distinct positive values: {pos.nunique()}")
print(df["log_ratio"].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]))

med = df.groupby("country")["share_val"].median()
df["big_half"] = df["country"].map(med >= med.median())  # top half of countries by median share

df.to_parquet(DIR / "balanced_ddos_panel_v2.parquet", index=False)
print("saved", len(df), "rows,", df["date"].nunique(), "days, from", df["date"].min().date())
