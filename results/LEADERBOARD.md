# Leaderboard

| Agent / model / input | n | Score | Exact | Decision | Fields | Reasons F1 | Steps | Sec/claim | $/claim |
|---|---|---|---|---|---|---|---|---|---|
| rules-ocr / tesseract / ocr | 96 | 0.753 | 45% | 76% | 83% | 0.67 | 4.8 | 0.4 | – |

## Decision accuracy by scenario

| Scenario | rules-ocr / tesseract / ocr |
|---|---|
| clean | 50% |
| invalid_npi | 92% |
| provider_not_enrolled | 100% |
| member_not_eligible | 92% |
| timely_filing | 33% |
| missing_prior_auth | 83% |
| missing_diagnosis | 92% |
| total_mismatch | 67% |

## By scan difficulty (field accuracy / exact)

| Difficulty | rules-ocr / tesseract / ocr |
|---|---|
| easy | 89% / 75% |
| medium | 86% / 38% |
| hard | 73% / 22% |

## Most-missed fields

- **rules-ocr / tesseract / ocr**: lines (59), date_received (54), tax_id (19), provider_name (16), total_charge (14)
