# Favourite-longshot bias (FLB)

Pre-registered 2026-12-09 (`logs/trials_log.md`). Six leagues D1, E0, E1, F1, I1, SP1; date < 2023-07-01 (holdout untouched). Reported numbers are on validation seasons 2019/20-2022/23; development seasons are not shown.

Matches: dev 33292, validation 9411.
Pooled over H/D/A outcomes; one row per (match, outcome). All CIs are paired block bootstraps by iso-week via `metrics.paired_bootstrap` (n_boot=2000 for residuals/ROI, 1000 for slopes).

## 1. H1: Pinnacle close, multiplicative margin — do longshots over-price?

| band         |     n |   implied |   observed |   residual |   ci_low |   ci_high |
|:-------------|------:|----------:|-----------:|-----------:|---------:|----------:|
| [0.00, 0.05) |   111 |     0.04  |      0.063 |     0.0226 |  -0.022  |    0.0829 |
| [0.05, 0.10) |   687 |     0.08  |      0.087 |     0.0072 |  -0.0139 |    0.0297 |
| [0.10, 0.15) |  1479 |     0.128 |      0.128 |     0.0008 |  -0.0165 |    0.0179 |
| [0.15, 0.25) |  5985 |     0.208 |      0.205 |    -0.0024 |  -0.0123 |    0.0072 |
| [0.25, 0.40) | 12468 |     0.305 |      0.301 |    -0.0034 |  -0.0083 |    0.0013 |
| [0.40, 0.60) |  5280 |     0.487 |      0.49  |     0.0032 |  -0.0097 |    0.0155 |
| [0.60, 1.00) |  2217 |     0.699 |      0.713 |     0.0142 |  -0.0037 |    0.0323 |

Residual = observed - implied; negative in a low-probability band means the market over-states longshot win rates (classic FLB).

- slope b = 1.009 (95% CI 0.964 to 1.051); intercept a = +0.006

## 2. H2: do power and Shin remove it?

### Pinnacle close, power

| band         |     n |   implied |   observed |   residual |   ci_low |   ci_high |
|:-------------|------:|----------:|-----------:|-----------:|---------:|----------:|
| [0.00, 0.05) |   163 |     0.037 |      0.055 |     0.0181 |  -0.0161 |    0.0565 |
| [0.05, 0.10) |   808 |     0.079 |      0.1   |     0.0208 |   0.0013 |    0.0433 |
| [0.10, 0.15) |  1504 |     0.128 |      0.131 |     0.0033 |  -0.0128 |    0.0195 |
| [0.15, 0.25) |  6050 |     0.208 |      0.208 |     0.0003 |  -0.0099 |    0.0104 |
| [0.25, 0.40) | 12117 |     0.304 |      0.302 |    -0.0019 |  -0.0067 |    0.0032 |
| [0.40, 0.60) |  5244 |     0.487 |      0.487 |    -0.0003 |  -0.0127 |    0.0115 |
| [0.60, 1.00) |  2341 |     0.705 |      0.704 |    -0.0011 |  -0.0187 |    0.0158 |

- slope b = 0.970 (95% CI 0.926 to 1.011); intercept a = -0.019

### Pinnacle close, shin

| band         |     n |   implied |   observed |   residual |   ci_low |   ci_high |
|:-------------|------:|----------:|-----------:|-----------:|---------:|----------:|
| [0.00, 0.05) |   152 |     0.037 |      0.059 |     0.0219 |  -0.0148 |    0.0648 |
| [0.05, 0.10) |   777 |     0.08  |      0.098 |     0.0181 |  -0.0017 |    0.0391 |
| [0.10, 0.15) |  1487 |     0.128 |      0.13  |     0.0027 |  -0.0143 |    0.0195 |
| [0.15, 0.25) |  6032 |     0.208 |      0.207 |    -0.0006 |  -0.0109 |    0.0096 |
| [0.25, 0.40) | 12203 |     0.304 |      0.302 |    -0.0023 |  -0.0072 |    0.0027 |
| [0.40, 0.60) |  5264 |     0.487 |      0.487 |     0.0006 |  -0.0118 |    0.0124 |
| [0.60, 1.00) |  2312 |     0.703 |      0.706 |     0.0032 |  -0.0144 |    0.0206 |

- slope b = 0.982 (95% CI 0.937 to 1.022); intercept a = -0.012

## 3. H3: soft books vs Pinnacle (common support, 2019/20-2022/23)

### Soft-book average close (AvgC*), multiplicative

| band         |     n |   implied |   observed |   residual |   ci_low |   ci_high |
|:-------------|------:|----------:|-----------:|-----------:|---------:|----------:|
| [0.00, 0.05) |    87 |     0.041 |      0.057 |     0.0161 |  -0.0305 |    0.0787 |
| [0.05, 0.10) |   646 |     0.081 |      0.087 |     0.0061 |  -0.0138 |    0.0276 |
| [0.10, 0.15) |  1400 |     0.128 |      0.124 |    -0.0041 |  -0.0211 |    0.0136 |
| [0.15, 0.25) |  5944 |     0.208 |      0.203 |    -0.005  |  -0.015  |    0.0047 |
| [0.25, 0.40) | 12691 |     0.304 |      0.301 |    -0.0031 |  -0.0079 |    0.0018 |
| [0.40, 0.60) |  5314 |     0.486 |      0.492 |     0.0056 |  -0.0071 |    0.018  |
| [0.60, 1.00) |  2151 |     0.697 |      0.715 |     0.0186 |   0.0014 |    0.0355 |

- slope b = 1.030 (95% CI 0.983 to 1.073); intercept a = +0.019

### Bet365 close (B365C*), multiplicative

| band         |     n |   implied |   observed |   residual |   ci_low |   ci_high |
|:-------------|------:|----------:|-----------:|-----------:|---------:|----------:|
| [0.00, 0.05) |    86 |     0.043 |      0.07  |     0.0265 |  -0.0311 |    0.0975 |
| [0.05, 0.10) |   640 |     0.081 |      0.089 |     0.0078 |  -0.0123 |    0.0286 |
| [0.10, 0.15) |  1456 |     0.128 |      0.126 |    -0.0019 |  -0.018  |    0.0143 |
| [0.15, 0.25) |  6205 |     0.209 |      0.203 |    -0.0054 |  -0.015  |    0.0039 |
| [0.25, 0.40) | 12273 |     0.303 |      0.302 |    -0.0013 |  -0.0061 |    0.0036 |
| [0.40, 0.60) |  5359 |     0.488 |      0.49  |     0.0023 |  -0.0105 |    0.0145 |
| [0.60, 1.00) |  2211 |     0.695 |      0.71  |     0.0148 |  -0.0022 |    0.0324 |

- slope b = 1.018 (95% CI 0.973 to 1.061); intercept a = +0.012

### Paired slope difference (soft - Pinnacle, same matches)

- Avg close minus Pinnacle close (mult.): +0.021 (95% CI +0.018 to +0.023), n_common=28227.
- B365 close minus Pinnacle close (mult.): +0.009 (95% CI +0.005 to +0.013), n_common=28224.

Negative = soft book's slope is further below 1 than Pinnacle's, i.e. stronger FLB.

## 4. H4: flat-stake ROI by band at Pinnacle close

### Pinnacle close, multiplicative margin

| band         |     n |   mean_odds |     roi |   ci_low |   ci_high |
|:-------------|------:|------------:|--------:|---------:|----------:|
| [0.00, 0.05) |   111 |       24.82 |  0.4064 |  -0.5953 |    1.7616 |
| [0.05, 0.10) |   687 |       12.53 |  0.072  |  -0.1808 |    0.3404 |
| [0.10, 0.15) |  1479 |        7.72 | -0.0196 |  -0.1497 |    0.1131 |
| [0.15, 0.25) |  5985 |        4.78 | -0.0387 |  -0.0832 |    0.0058 |
| [0.25, 0.40) | 12468 |        3.25 | -0.036  |  -0.0528 |   -0.0192 |
| [0.40, 0.60) |  5280 |        2.03 | -0.0165 |  -0.043  |    0.0085 |
| [0.60, 1.00) |  2217 |        1.4  | -0.0047 |  -0.0307 |    0.0216 |

### Pinnacle close, power margin

| band         |     n |   mean_odds |     roi |   ci_low |   ci_high |
|:-------------|------:|------------:|--------:|---------:|----------:|
| [0.00, 0.05) |   163 |       22.6  |  0.1813 |  -0.5586 |    1.0466 |
| [0.05, 0.10) |   808 |       11.51 |  0.1343 |  -0.0922 |    0.3902 |
| [0.10, 0.15) |  1504 |        7.35 | -0.0533 |  -0.1746 |    0.0679 |
| [0.15, 0.25) |  6050 |        4.69 | -0.042  |  -0.0889 |    0.0022 |
| [0.25, 0.40) | 12117 |        3.24 | -0.0335 |  -0.0504 |   -0.0157 |
| [0.40, 0.60) |  5244 |        2.04 | -0.0161 |  -0.0417 |    0.0083 |
| [0.60, 1.00) |  2341 |        1.42 | -0.0107 |  -0.0363 |    0.0135 |

### Pinnacle close, shin margin

| band         |     n |   mean_odds |     roi |   ci_low |   ci_high |
|:-------------|------:|------------:|--------:|---------:|----------:|
| [0.00, 0.05) |   152 |       23.02 |  0.2668 |  -0.5192 |    1.2    |
| [0.05, 0.10) |   777 |       11.72 |  0.1212 |  -0.111  |    0.3628 |
| [0.10, 0.15) |  1487 |        7.44 | -0.0454 |  -0.173  |    0.0835 |
| [0.15, 0.25) |  6032 |        4.72 | -0.0418 |  -0.0887 |    0.0044 |
| [0.25, 0.40) | 12203 |        3.24 | -0.0343 |  -0.0516 |   -0.0165 |
| [0.40, 0.60) |  5264 |        2.04 | -0.0163 |  -0.042  |    0.0086 |
| [0.60, 1.00) |  2312 |        1.41 | -0.0097 |  -0.0355 |    0.0157 |

## 5. Verdict

- H1 (Pinnacle close, multiplicative: slope > 1): **tie (CI straddles 1)** (b = 1.009, CI 0.964-1.051).
- H2 (Shin / power leave slope CI straddling 1): Shin? yes (b = 0.982, CI 0.937-1.022); power? yes (b = 0.970, CI 0.926-1.011).
- H3 (soft slope > Pinnacle slope, i.e. stronger FLB): Avg close **SUPPORTED** (diff +0.021, CI +0.018 to +0.023); B365 **SUPPORTED** (diff +0.009, CI +0.005 to +0.013).
- H4 (no Pinnacle-close band has positive flat-stake ROI): **SUPPORTED (no band has CI above 0)**.
- Several hypotheses were tested; single-band p-values should be read with that in mind. Confidence intervals are percentile block bootstraps by week, not frequentist p-values. Direction of H1-H3 was corrected in `logs/trials_log.md` on 2026-12-09 (slope sign).

Figure: `reports/flb_calibration.png`.
