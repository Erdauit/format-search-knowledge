# Few-shot, LoRA or QLoRA for Kazakh–Russian complaints

DSSC5113 Deep Learning, final project, Option C. Yerdauit Torekhan.

**Research question.** Which adaptation of Qwen2.5-1.5B-Instruct (few-shot prompting, LoRA, or LoRA on a 4-bit base, QLoRA) gives the best quality per unit of compute for extracting four fields and writing a reply from customer complaints in Kazakh, Russian or both?

The hypotheses, metrics and analysis plan were written before any training run and tagged `preregistered`; every later change is listed in [HYPOTHESES.md](HYPOTHESES.md), section 8.

## Main result

Test set: 150 real complaints, `free` (greedy) decoding, field exact match averaged over the four fields (an invalid JSON scores 0 on all four). Mean and standard deviation over three seeds (three exemplar sets for few-shot).

| Setup | Field accuracy | Valid JSON | Hallucination rate | Hallucinated fields | Peak GPU memory (train / test) | Latency median / p90 | Training time |
|---|---|---|---|---|---|---|---|
| Few-shot, k = 3 | 0.553 ± 0.045 | 100% | 52% [38, 63] | 72.6% | – / 4.54 GB | 2.96 s / 7.69 s | – |
| LoRA, r = 32 | 0.774 ± 0.013 | 100% | 18% [8, 28] | 18.6% | 4.14 GB / 4.37 GB | 4.80 s / 6.83 s | 655 s |
| QLoRA, r = 32 | 0.776 ± 0.013 | 100% | 15% [7, 25] | 14.5% | 2.20 GB / 2.43 GB | 5.94 s / 8.41 s | 691 s |

**LoRA − few-shot = +0.222, 95% CI [0.183, 0.261]** (paired bootstrap over the same 150 complaints, B = 10,000). QLoRA − LoRA = +0.002 [−0.014, 0.018]. Hallucinations follow the written rubric ([docs/hallucination_rubric.md](docs/hallucination_rubric.md)): the *hallucination rate* is the share of outputs with a hallucinated field or reply, on a blind sample of 60 complaints (95% CI); *hallucinated fields* is the share of fields the complaint leaves unstated (no product named, no request made) for which the model still asserts a value, on all 150. Latency is per request at batch size 1 with the adapter unmerged, as evaluated; merged into the weights, LoRA takes 2.40 s against 2.60 s for few-shot (exploratory, validation). Hardware: one RTX 4060 Ti 8 GB.

**Exploratory, after the test** (written into HYPOTHESES.md before running, one seed): LoRA on Qwen2.5-0.5B with the same settings scores 0.727, above few-shot on the 1.5B model by +0.174 [0.129, 0.218]; few-shot at 0.5B collapses on Kazakh (0.292). A Kazakh-extended tokenizer (ISSAI) would cut the tokens of our Kazakh complaints 2.05×.

Everything else (the error decomposition over the 819 possible answers, the per-language and per-field analysis, the negative results, where 4-bit damage lands) is in the report and in [notebooks/analysis.ipynb](notebooks/analysis.ipynb), which recomputes every number from the saved predictions.

## Repository

| Path | What |
|---|---|
| `fsk/` | the package: schema, prompt, model loading, decoders, scoring, training loop, analysis |
| `scripts/` | one script per step: `train.py`, `evaluate.py`, `select_config.py`, `run_test.py`, `latency.py`, `quant_damage.py`, `demo.py`, … |
| `configs/train.json` | fixed training settings (steps, batch, warm-up, dropout) |
| `schema/labels.json` | the closed label lists: 13 × 3 × 7 × 3 = 819 valid answers |
| `data/` | the test, validation and training sets ([data/README.md](data/README.md)) |
| `predictions/` | saved outputs of every evaluated run: `*.jsonl` per complaint and decoder, `*.json` summaries, `*.logprobs.pt` (log-probabilities of all 819 answers) |
| `runs/` | training records, the selection, analysis results and [runs/experiment_log.csv](runs/experiment_log.csv), one row per run |
| `notebooks/analysis.ipynb` | every reported number, table and figure |
| `tests/` | unit tests (`python -m pytest`) |

## Data

- **Test** ([data/test/test.csv](data/test/test.csv)): 150 real complaints, mostly public Threads posts addressed to marketplaces and delivery services (59 with Kazakh as the main language, 14 of them purely Kazakh; 91 Russian). Frozen before the reported models were trained: the commit tagged `test-frozen` records its SHA-256 (`efab8316…1011ad`); the file was published later, unchanged.
- **Validation** ([data/val/val.csv](data/val/val.csv)): 45 real complaints. Test and validation are split by author: no author appears in both.
- **Training**: 720 synthetic complaints written by a language model and marked `synthetic = true`, plus 151 KazSAnDRA marketplace reviews (CC BY 4.0) relabeled for this schema. No training source overlaps the evaluation sources.
- **Privacy**: names, addresses, order numbers and personal nicknames are replaced by `[NAME]`, `[ADDRESS]`, `[ORDER_ID]`; company handles (`@kaspi.kz`) stay. Raw posts and links stay local.
- **Who labeled**: I labeled the real complaints myself using the labeling guide below. Claude Chat helped me with coding, data-related work, and writing the project text; it did not label these complaints.

## Labeling rules

The full guide is [docs/labeling_guide.md](docs/labeling_guide.md). In short:

- **Scope.** Goods that arrived damaged (including not working), wrong (another item, size, colour, model, incomplete set) or late (including never). Out of scope: service-only complaints, quality problems with no delivery problem, problems shown only in a photo, purchases in a shop, food complaints only about taste, posts by someone the order does not belong to, general complaints with no order of the author's own, parcels refused unopened.
- **`problem_type`**: when several apply, `damaged` > `wrong_item` > `late`. Damaged packaging with intact goods is not `damaged`. Wrong size or colour is `wrong_item`.
- **`customer_request`**: only an explicit request to the seller or delivery service counts; the first one wins. `refund` (money back), `replacement`, `compensation` (partial refund, bonuses), `status_update` (where or when), `cancel_order`, `other`, `none` (no explicit request; questions to other readers count as `none`).
- **`product`**: set only if the goods are named; a marketplace or post service names no category (`unknown`). A single-category seller names it (KFC → `food`).
- **`language`**: `mixed` when the other language contributes a whole phrase or at least two content words; established loanwords (телефон, курьер, интернет) do not count. For `mixed`, `main_language` is the language of most content words.
- **Ambiguous cases** get `ambiguous = true` and the reason in `notes`; the label is still the best single choice.

Labeled examples (invented to illustrate the rules; real complaints are in the test file):

| Complaint | product | problem_type | customer_request | language | Why |
|---|---|---|---|---|---|
| Тапсырысым бір аптадан бері келмей жатыр. Қашан жеткізесіздер? | unknown | late | status_update | kk | goods not named; "when" asks for status |
| Заказ келді, бірақ телефонның экраны сынған. Верните деньги, пожалуйста | electronics | damaged | refund | mixed (kk) | a whole Russian phrase plus "заказ" |
| Заказывала кроссовки 38 размера, прислали 40. Поменяйте. | shoes | wrong_item | replacement | ru | wrong size is a wrong item |
| Обещали во вторник, привезли в пятницу, коробка мятая, но блендер целый. | home_appliances | late | none | ru | only the packaging is damaged; no explicit request |
| Курьер әкелген пакет су болып қалыпты, ішіндегі кітаптар бүлінген. | books_stationery | damaged | none | kk | "курьер" is a loanword and does not make the text mixed |
| Короче, заказ әлі жоқ, вообще ештеңе жазбайсыздар | unknown | late | none | mixed (kk) | colloquial Russian insertions; no request |

## Reproduce

Python 3.13, Windows 11, CUDA 12.8, one 8 GB GPU.

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -m pytest
```

| Result | Command |
|---|---|
| validation grid and selection (writes `runs/selection.json`) | `python scripts/select_config.py` |
| one training run, e.g. LoRA seed 0 | `python scripts/train.py --setup lora --rank 32 --lr 0.0003 --seed 0 --train data/train/train.csv data/train/kazsandra.csv` |
| one evaluation, e.g. few-shot exemplar set 0 | `python scripts/evaluate.py --setup fs --k 3 --seed 0 --split test` |
| the single test evaluation of all nine final runs | `python scripts/run_test.py` |
| latency with and without merging | `python scripts/latency.py --adapter checkpoints/lora_r32_lr0.0003_s0_syn+kz` |
| NF4 damage on FLORES-200 (H6a, H7); needs FLORES-200 in `data/external/flores200` ([docs/data_sources.md](docs/data_sources.md)) | `python scripts/quant_damage.py` |
| token cost of three tokenizers on FLORES-200 (exploratory) | `python scripts/token_tax.py` |
| the 0.5B model with the same settings (exploratory) | `python scripts/run_scale.py` |
| the experiment log | `python scripts/experiment_log.py` |
| every number in the report | run `notebooks/analysis.ipynb` top to bottom |

Seeds: training seeds 0, 1, 2; few-shot exemplar sets 0, 1, 2; bootstrap seed 20261212. The exact command of every run is in [runs/experiment_log.csv](runs/experiment_log.csv). The model revision is pinned in `fsk/model.py`.

## Weights and demo

Trained adapters (LoRA and QLoRA, r = 32, seeds 0–2): https://github.com/Erdauit/format-search-knowledge/releases/download/v1.0/adapters_r32.zip. Unzip the archive into `checkpoints/`, so that `checkpoints/lora_r32_lr0.0003_s0_syn+kz/adapter_model.safetensors` exists; the demo loads the seed-0 adapters from there.

```
python scripts/demo.py                 # LoRA, type a complaint, get the JSON line and the reply
python scripts/demo.py --setup fs      # few-shot baseline
python scripts/demo.py --text "Заказала платье, пришло порванное. Верните деньги."
```

At the prompt, `/decoder mbr` shows the exact MBR answer with the probability of each field value, `/add <text>` changes the instruction live, `/reset` restores it.

Without CUDA the demo runs on a Mac's Apple GPU or on the CPU; QLoRA then needs its NF4 base dequantized to bf16 (`python scripts/export_nf4_base.py` on a CUDA machine). Setup on a Mac and over SSH: [docs/demo_setup.md](docs/demo_setup.md).

## AI use

I used Claude Chat to help with coding, data-related work, and writing the project text. I chose the task and research questions, collected and labeled the complaints myself, made the design decisions, and checked the results.
