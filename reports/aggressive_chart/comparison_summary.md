# Aggressive Chart-Only Ablation

| Metric | Balanced | Aggressive chart-only |
| --- | ---: | ---: |
| Mean ΔE after | 4.448 | 4.121 |
| Median ΔE after | 4.057 | 3.737 |
| Images with ΔE > 8 | 2 | 0 |
| Images with ΔE > 5 | 24 | 17 |
| Mean clip fraction estimate | 0.0068 | 0.1437 |
| YOLO-World success count | 100 | 99 |
| YOLO-World mean runtime (s) | 1.701 | 1.708 |

## Interpretation

- Aggressive chart-only tuning improves chart-match metrics, but it does so by heavily favoring quadratic transforms.
- The improvement in chart ΔE is accompanied by a large increase in clipping and one YOLO-World analysis failure, indicating that better chart matching does not automatically yield better downstream imagery.

## Most Improved Images

- `P8250039`: ΔE `5.17 -> 3.56`, clip `0.028 -> 0.101`
- `P8250092`: ΔE `9.41 -> 7.87`, clip `0.058 -> 0.123`
- `P8250018`: ΔE `4.65 -> 3.16`, clip `0.011 -> 0.067`
- `P8250162`: ΔE `5.51 -> 4.20`, clip `0.058 -> 0.245`
- `P8250059`: ΔE `6.10 -> 4.97`, clip `0.002 -> 0.372`
- `P8250016`: ΔE `4.39 -> 3.36`, clip `0.013 -> 0.074`
- `P8250127`: ΔE `5.29 -> 4.45`, clip `0.005 -> 0.254`
- `P8250069`: ΔE `7.92 -> 7.12`, clip `0.019 -> 0.065`
- `P8250150`: ΔE `4.06 -> 3.26`, clip `0.005 -> 0.113`
- `P8250033`: ΔE `4.06 -> 3.31`, clip `0.003 -> 0.200`

## Highest Aggressive Clip Fractions

- `P8250057`: aggressive clip `0.719`, aggressive ΔE `3.44`
- `P8250036`: aggressive clip `0.656`, aggressive ΔE `4.64`
- `P8250098`: aggressive clip `0.550`, aggressive ΔE `5.33`
- `P8250070`: aggressive clip `0.549`, aggressive ΔE `3.39`
- `P8250008`: aggressive clip `0.547`, aggressive ΔE `3.36`
- `P8250006`: aggressive clip `0.462`, aggressive ΔE `3.77`
- `P8250171`: aggressive clip `0.446`, aggressive ΔE `3.37`
- `P8250073`: aggressive clip `0.427`, aggressive ΔE `3.84`
- `P8250009`: aggressive clip `0.386`, aggressive ΔE `3.74`
- `P8250059`: aggressive clip `0.372`, aggressive ΔE `4.97`

## YOLO-World Failure In Aggressive Run

- `P8250098`: status `analysis_failed`, failure `analysis_failed`
