# Data

| File | Pool |
|---|---|
| `test/test.csv` | test: 150 real complaints, frozen by SHA-256 in the commit tagged `test-frozen` |
| `val/val.csv` | validation: 45 real complaints, authors not in the test set |
| `train/train.csv` | training: 720 synthetic complaints (`synthetic = true`) |
| `train/kazsandra.csv` | training: 151 KazSAnDRA marketplace reviews (CC BY 4.0), relabeled for this schema |
| `raw/` | originals (screenshots, unredacted text). Local only, never committed |

The header is in [TEMPLATE.csv](TEMPLATE.csv).

## Columns

| Column | Meaning |
|---|---|
| `id` | `t_0001` (test), `v_0001` (validation), `tr_00001` (training) |
| `text` | the complaint, verbatim except for anonymization |
| `split` | `test`, `val` or `train` |
| `source_type` | test and validation: `forwarded` (a message to a seller or support, sent to us by its author), `post` (a public post addressed to a company), `comment` (a public comment under a company's post), `telegram`. Training: `kazsandra`, `synthetic` |
| `source_ref` | the source without personal data, e.g. `forwarded:whatsapp`, `post:threads:qazpost` (platform and the company addressed), `comment:instagram`, `telegram:<public chat>`. Links to single posts stay in `raw/`, because they reveal the author |
| `collected_at` | date of collection, `YYYY-MM-DD` |
| `author_group` | salted hash of the author or the order. The salt is kept locally, so the hash cannot be reversed by trying known nicknames. All complaints of one group stay in one split |
| `language` | `kk`, `ru`, `mixed` |
| `main_language` | `kk` or `ru`, filled only when `language = mixed` |
| `product`, `problem_type`, `customer_request` | values from [schema/labels.json](../schema/labels.json) |
| `ambiguous` | `true` if the labeler hesitated; the reason goes into `notes` |
| `synthetic` | always `false` in test and validation |
| `raw_sha256` | SHA-256 of the original screenshot in `raw/`; for a complaint without one, SHA-256 of the salt and the original text. Unsalted, the hash would let anyone recover a masked phone number by trying all of them |
| `notes` | free text |

Training rows add `generator` (model and date), `prompt_version` and `reference_reply`, the reply the model is trained to produce.

## How the test and validation sets are built

Everything before step 5 happens in `raw/`, which is never committed.

1. **Collect.** Paste complaints you get by hand (forwarded messages, Threads posts, public comments) into `raw/inbox_manual.xlsx`, one per row; for a post, put its link into `notes` (it stays local); screenshots go into `raw/` and their file names into `raw_file`. `author` is any name or phone that identifies the author; it is only used to compute a salted hash. Threads posts are collected by hand (Threads forbids automated collection): copy a whole page of search results into a `.txt` file in `raw/threads/`, and `python scripts/import_threads.py` splits it into posts in `raw/inbox_threads.xlsx`. Telegram candidates come from public chats exported with Telegram Desktop (Export chat history → JSON) into `raw/telegram_exports/`, then `python scripts/import_telegram_export.py`, which writes `raw/inbox_tg_<chat>.xlsx`. With Telegram API keys, `python scripts/collect_telegram.py` does the same without manual exports. Steps are at the top of each script.
2. **Prepare.** `python scripts/prepare.py` adds new candidates to `raw/labeling.xlsx`. It masks numbers, links and nicknames, hashes the author, suggests a language and marks near duplicates `keep=no`. Rows already in the sheet are never changed, so it can be re-run after every batch.
3. **Label.** Planned: two annotators label every candidate independently ([labeling guide](../docs/labeling_guide.md#double-annotation-and-agreement)). `python scripts/annotation.py make` writes one file per annotator to `raw/annotation/`; `agree` reports agreement and lists disagreements in `raw/annotation/adjudication.xlsx` for you to settle; `apply` writes the labels into `raw/labeling.xlsx`. There, replace names and addresses the regex missed. The `notes` column is published.
4. **Split.** `python scripts/split.py` writes `test/test.csv` and `val/val.csv`. Authors do not cross sets. The test set keeps at least 150 complaints; validation gets the rest, at most 60, with the same language mix as the test and including the 20 calibration complaints.
5. **Check.** `python scripts/check_data.py --report runs/data_check.txt` must end with 0 errors, and every warning must be looked at.
6. **Freeze.** Done: the commit tagged `test-frozen` (2026-12-20 05:37, before any reported model was trained) records the SHA-256 of `test/test.csv` and `val/val.csv` in [HYPOTHESES.md](../HYPOTHESES.md), section 8. The files themselves were published later; `sha256sum data/test/test.csv` must still print `efab8316…1011ad`. From the tag on, `split.py` refuses to run and `check_data.py` fails if the test file changes.

## Rules

- **Test and validation:** real complaints only, collected by hand; no synthetic text, nothing from training sources.
- **Who labeled:** I labeled the real complaints myself using the [labeling guide](../docs/labeling_guide.md). Claude Chat helped with coding, data-related work, and writing the project text; it did not label the complaints.
- **Splitting:** by `author_group`, never by single complaints.
- **Freezing:** the test set was frozen by its hash before the reported models were trained and was never edited afterwards.
- **Details:** [labeling guide](../docs/labeling_guide.md), [data sources](../docs/data_sources.md).
