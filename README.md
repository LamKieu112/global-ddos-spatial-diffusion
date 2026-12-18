# Spatial Spillover of Application-Layer (L7) DDoS Attacks, 2022–2025

When one country is hit by an unusual surge of application-layer (L7) DDoS traffic, do the countries linked to it follow the next day? This project tests that question on **170 countries** over **four years** (29 Jan 2022 – 31 Dec 2025) using daily Moran's I, a degree-preserving placebo test and a two-way fixed-effects (TWFE) panel model with a one-day lag.

📄 **Full report:** [`report/Spatial_Spillover_of_Application-Layer_DDoS_Attacks_2022_2025.pdf`](report/Spatial_Spillover_of_Application-Layer_DDoS_Attacks_2022_2025.pdf)

## Background: extension of the 3-country study

This project directly extends an earlier time-series study of three countries, Ukraine (`UA`), Israel (`IL`) and Germany (`DE`), which combined daily attack data with GDELT geopolitical event data. That study found that the daily attack fluctuations of the three countries were **almost independent** of one another.

The extension scales the question up to **170 countries** to test whether attacks spread through **geographic borders (`W1`)** or through **political relationship networks (`W2`)**.

## At a glance

| Item | Value |
|---|---|
| Countries tracked continuously | 170 |
| Calendar days observed | 1,430 (29 Jan 2022 – 31 Dec 2025) |
| Balanced-panel observations | 243,100 |
| Data source | Cloudflare Radar API (share of L7 attack targets, daily) |
| Outcome variable | `log_ratio_w`: log of today's traffic ÷ rolling 28-day median, winsorised at the 1st/99th percentile (robustness: `lr_rank`) |
| Networks tested | **W1** geographic neighbours · **W2** political alliance/rivalry network (25 countries, 40 edges) and variants |
| Main finding | A small but fairly consistent one-day-lag spillover appears **only along the Russia–Ukraine–Eastern Europe axis** |

## Key findings

- **No spillover through the pooled political network.** The pooled W2 network does not outperform 1,000 degree-preserving random networks (p_emp = 0.477); removing border-sharing edges (W2′) gives p_emp = 0.886.
- **Persistence dominates.** A country's own previous-day value is by far the strongest predictor (τ ≈ 0.46–0.52); within-country R² is about 0.21–0.27.
- **Eastern Europe is the one exception.** The 11-country, 19-edge Eastern Europe axis is significant in both same-day and one-day-lag Moran's I (p = 0.005), and has a positive lagged coefficient in the TWFE model (η ≈ +0.055, p = 0.032; excluding the top-5 countries η ≈ +0.055, p = 0.033; on the 127-country complete-coverage sample η ≈ +0.049, p = 0.052).
- **Geographic spillover is weak and unstable.** Global W1 has η ≈ +0.010 (p = 0.033) in the full sample, which does not hold in the cleaner robustness sample.
- **Effect size is small.** The Eastern Europe η is roughly one-tenth of the persistence coefficient, rests on few countries and should be read as suggestive, not conclusive.

## Figures

### Figure 1 – Pooled political network vs. 1,000 random networks
The observed mean daily Moran's I for W2 (left) and W2′ (right) lies to the left of the 95th-percentile placebo threshold in both panels, so the pooled network produces no stronger correlation than random structure.

![Figure 1](plots/fig1_en.png)

### Figure 2 – Moran's I signals by network axis
Deviation of Moran's I from its null expectation (95% HAC confidence intervals). Only the Eastern Europe axis and the great-power group are significant in both the same-day and one-day-lag panels.

![Figure 2](plots/fig2_en.png)

### Figure 3 – Spillover coefficient η by network configuration
TWFE estimates (country + day fixed effects, country-clustered standard errors). Filled markers are p < 0.05. The Eastern Europe axis is the most consistently positive estimate across the three samples.

![Figure 3](plots/fig3_en.png)

### Figure 4 – Eastern Europe signal over time
Seven-day moving average of I − E[I] for the Eastern Europe axis versus the geographic-neighbour matrix W1_N2. The Eastern Europe series is concentrated in a few episodes rather than evenly spread (for example the start of the invasion in February 2022 and April 2024). This is descriptive only; the analysis does not test whether these events cause the peaks.

![Figure 4](plots/fig4_en.png)

## Method in brief

1. **Data.** Daily Cloudflare Radar series for the top 200 countries and territories, cleaned into a balanced panel of 170 countries. The three-day gap of 3–5 Nov 2023 (no data from Cloudflare) is left unfilled.
2. **Weight matrices.** W1 from Natural Earth 1:10m borders (land neighbours; islands linked to their three nearest neighbours). W2 is a hand-built political network along four axes: Eastern Europe, EU core, US Asia-Pacific allies, Israel and its regional adversaries. Variants: W2′ (border edges removed), Five Eyes, great-power rivalry group.
3. **Moran's I + placebo.** Daily same-day and one-day-lag Moran's I; 1,000 random networks keep each country's number of edges but reassign partners.
4. **Panel model.**

   ```
   y(i,t) = τ · y(i,t−1) + η · (W · y(t−1))(i) + μ(i) + δ(t) + ε(i,t)
   ```

   with country fixed effects μ, day fixed effects δ and country-clustered standard errors. Three samples are used: Set A (full), Set A without the top-5 countries, and Set C (127 countries with complete coverage).

## Repository structure

```
.
├── README.md
├── requirements.txt
├── generate_pdf_report.py      # builds the PDF report from moran_out/*.csv
├── moran_out/
│   ├── summary.csv
│   ├── placebo.csv
│   └── panel_results.csv
├── plots/                      # figures shown above
│   ├── fig1_en.png
│   ├── fig2_en.png
│   ├── fig3_en.png
│   └── fig4_en.png
└── report/                     # full report (PDF)
```

## Getting started

Requires Python 3.10 or newer.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python generate_pdf_report.py    # rebuilds the report from moran_out/*.csv
```

Collecting fresh data from the Cloudflare Radar API requires your own Cloudflare API token.

## Limitations

- The target country is assigned by the **billing country of the customer**, not the physical location of the server, which adds noise to tests of pure geographic contagion.
- Day fixed effects absorb global shocks, but regional campaigns against shared providers are not separately controlled.
- W2 is a fixed, hand-built network; the Israel–adversaries group is effectively untestable because Iran and Syria are missing from the panel.
- Many specifications were tested without a formal multiple-comparison correction, so p-values near 0.03 should be read with caution.
- η is a statistical association, not proof of a causal transmission mechanism.

## Data sources

- [Cloudflare Radar](https://radar.cloudflare.com/) – daily L7 DDoS attack-target share by country
- [Natural Earth](https://www.naturalearthdata.com/) – 1:10m administrative boundaries
