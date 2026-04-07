# LT1-Target Chart Matching Ablation

| Version | Mean ΔE after | Median ΔE after | Images with ΔE < 1 | Images with ΔE < 2 | Images with ΔE > 8 | Mean clip fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 4.448 | 4.057 | 0 | 0 | 2 | 0.0068 |
| aggressive | 4.121 | 3.737 | 0 | 0 | 0 | 0.1437 |
| lt1_target | 1.397 | 0.872 | 56 | 78 | 0 | 0.0000 |

## Key Result

- The LT1-target version pushes median chart error below 1 (`0.872`) and achieves `ΔE < 1` on `56/100` images.
- However, it does so by forcing every image through a nearest-palette chart mapping, which causes large downstream semantic drift even when the chart itself matches more closely.

## YOLO-World Outcome

- Balanced success count: `100`
- LT1-target success count: `100`
- Balanced mean runtime: `1.701 s`
- LT1-target mean runtime: `1.489 s`

## Prediction Drift vs Balanced

- Category drift count: `78`
- Hue drift count: `60`
- Rounded score drift count: `53`

## Example Images With Strong Drift

- `P8250005`: `D6 -> E6`
- `P8250006`: `C3 -> D2`
- `P8250008`: `D6 -> B3`
- `P8250013`: `E6 -> B5`
- `P8250016`: `B6 -> E5`
- `P8250018`: `E4 -> D6`
- `P8250019`: `B5 -> E6`
- `P8250022`: `E6 -> B4`
- `P8250024`: `C2 -> D2`
- `P8250026`: `E4 -> E3`
- `P8250027`: `C6 -> B4`
- `P8250030`: `D4 -> D5`
