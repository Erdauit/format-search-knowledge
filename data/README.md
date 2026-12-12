# Data

| File | Pool |
|---|---|
| `test/test.csv` | test: real, hand-labeled, frozen with the tag `test-frozen` |
| `val/val.csv` | validation: real, hand-labeled, authors not in the test set |
| `train/train.csv` | training: synthetic and real text from training-only sources |
| `raw/` | originals (screenshots, unredacted text). Local only, never committed |

The header is in [TEMPLATE.csv](TEMPLATE.csv).

## Columns

| Column | Meaning |
|---|---|
| `id` | `t_0001` (test), `v_0001` (validation), `tr_00001` (training) |
| `text` | the complaint, verbatim except for anonymization |
| `split` | `test`, `val` or `train` |
| `source_type` | `appstore`, `gplay`, `telegram`, `2gis`, `forwarded`, `synthetic`, … |
| `source_ref` | the source without personal data, e.g. `appstore:kz:<app id>`. Exact URLs of reviews stay in `raw/`, because they can reveal the author's nickname |
| `collected_at` | date of collection, `YYYY-MM-DD` |
| `author_group` | salted hash of the author or the order. The salt is kept locally, so the hash cannot be reversed by trying known nicknames. All complaints of one group stay in one split |
| `language` | `kk`, `ru`, `mixed` |
| `main_language` | `kk` or `ru`, filled only when `language = mixed` |
| `product`, `problem_type`, `customer_request` | values from [schema/labels.json](../schema/labels.json) |
| `ambiguous` | `true` if the labeler hesitated; the reason goes into `notes` |
| `synthetic` | always `false` in test and validation |
| `raw_sha256` | SHA-256 of the original file in `raw/` |
| `notes` | free text |

Training rows add `generator` (model and date), `prompt_version` and `reference_reply`, the reply the model is trained to produce.

## Rules

- **Test and validation:** real complaints only, collected and labeled by hand; no synthetic text, nothing from training sources.
- **Splitting:** by `author_group`, never by single complaints.
- **Freezing:** the test set is committed before the first training run and never edited afterwards.
- **Details:** [labeling guide](../docs/labeling_guide.md), [data sources](../docs/data_sources.md).
