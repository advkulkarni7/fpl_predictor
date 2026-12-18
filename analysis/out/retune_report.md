# Re-tune report

Fitted on 2025/26 and this season pooled. Apply only after the ranking test and paired replay.

## Mix weights

| Position | Current | Proposed |
|---|---|---|
| Goalkeeper | {'v2': 0.9, 'ppg90': 0.1} | {'v2': 0.7, 'ppg90': 0.3} |
| Defender | {'v2': 0.9, 'ppg90': 0.1} | {'v2': 0.7, 'ppg90': 0.3} |
| Midfielder | {'old': 0.4, 'v2': 0.6} | {'v2': 0.6, 'old': 0.4} |
| Forward | {'v2': 0.9, 'ppg90': 0.1} | {'v2': 0.9, 'ppg90': 0.1} |

## Rescale (a, b[, kink k, extra slope d])

| Position | Source | Current | Proposed |
|---|---|---|---|
| Goalkeeper | old | (1.214, 0.678) | (1.426, 0.615) |
| Goalkeeper | v2 | (-0.38, 1.161) | (-0.366, 1.186) |
| Goalkeeper | ppg90 | (1.076, 0.563) | (1.14, 0.571) |
| Defender | old | (0.751, 0.83) | (0.784, 0.811) |
| Defender | v2 | (0.125, 0.928) | (0.157, 0.911) |
| Defender | ppg90 | (0.946, 0.552) | (0.96, 0.543) |
| Midfielder | old | (0.805, 0.839) | (0.82, 0.831) |
| Midfielder | v2 | (0.112, 0.917) | (0.148, 0.903) |
| Midfielder | ppg90 | (0.908, 0.585) | (0.959, 0.557) |
| Forward | old | (1.005, 0.809) | (1.049, 0.802) |
| Forward | v2 | (0.137, 0.943, 3.514, 0.1) | (0.121, 0.964, 3.495, 0.05) |
| Forward | ppg90 | (1.049, 0.551) | (1.055, 0.559) |

## Ranking (within position, active players)

| Season | Position | Current | Proposed |
|---|---|---|---|
| 2025-26 | Goalkeeper | 0.3751 | 0.3658 |
| 2025-26 | Defender | 0.4616 | 0.4567 |
| 2025-26 | Midfielder | 0.5329 | 0.5329 |
| 2025-26 | Forward | 0.5628 | 0.5627 |
| 2025-26 | All | 0.4831 | 0.4795 |
| 2026-27 | Goalkeeper | 0.2847 | 0.3169 |
| 2026-27 | Defender | 0.4136 | 0.4224 |
| 2026-27 | Midfielder | 0.5394 | 0.5393 |
| 2026-27 | Forward | 0.5761 | 0.5761 |
| 2026-27 | All | 0.4535 | 0.4637 |

## Top-50 actual / predicted by position

| Position | Current | Proposed |
|---|---|---|
| Goalkeeper | 1.013 | 1.021 |
| Defender | 1.025 | 1.081 |
| Midfielder | 1.02 | 1.029 |
| Forward | 1.004 | 1.009 |

## Scale per week ahead (HORIZON_SCALE)

Predicted / actual before any week scale, both seasons pooled.

| Week ahead | Predicted / actual (unscaled) | Current scale | Proposed |
|---|---|---|---|
| 2 | 1.023 | 0.972 | 0.977 |
| 3 | 1.036 | 0.967 | 0.965 |
| 4 | 1.06 | 0.931 | 0.943 |
| 5 | 1.055 | 0.938 | 0.948 |
| 6 | 1.062 | 0.936 | 0.942 |
| 7 | 1.077 | 0.912 | 0.928 |
| 8 | 1.086 | 0.903 | 0.921 |
