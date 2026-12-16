# Format, Search, or Knowledge?

**Where small LLMs fail at structured extraction from Kazakh–Russian customer complaints, and which of those failures LoRA and QLoRA actually fix.**

Individual final project for DSSC5113 Deep Learning, Option C: what is the cheapest way to adapt a small LLM?

## Research question

> Which adaptation of an LLM with at most 1.5B parameters (few-shot prompting, LoRA, or LoRA on a 4-bit quantized base, QLoRA) gives the best extraction quality per unit of compute on real customer complaints written in Kazakh, Russian, or a mix of both?

The sub-questions, hypotheses, metrics and analysis plan are preregistered in [HYPOTHESES.md](HYPOTHESES.md), committed before any training run.

## Task

**Input:** a customer complaint about goods that arrived damaged, arrived wrong, or arrived late, written in Kazakh, Russian, or both.

**Output:** one JSON object on one line, a blank line, then a short polite reply in the language of the complaint.

```
Заказывала кроссовки 38 размера, прислали 40. Поменяйте.
```
```
{"product": "shoes", "problem_type": "wrong_item", "customer_request": "replacement", "language": "ru"}

Здравствуйте! Приносим извинения, что вам прислали не тот размер. Мы оформим замену на 38-й размер.
```

The reply may only use facts stated in the complaint. Anything else counts as a hallucination ([rubric](docs/hallucination_rubric.md)).

## Why the number 819 matters

Every field takes its value from a closed list ([schema/labels.json](schema/labels.json)), so there are exactly 13 × 3 × 7 × 3 = **819** valid answers. Because the answer space is finite, we can score every valid answer under the model and get the exact distribution p(y | x) over all of them. That gives four decoders for every model:

| Decoder | What it does |
|---|---|
| `free` | ordinary greedy generation; the output is parsed afterwards |
| `cd` | greedy decoding with a grammar mask that only allows the 819 answers |
| `map` | the single most probable of the 819 answers |
| `mbr` | for each field, the value with the highest marginal probability: the Bayes-optimal rule for our metric |

Their scores split every model's error into four parts:

```
1 − s_free = (s_cd − s_free) + (s_map − s_cd) + (s_mbr − s_map) + (1 − s_mbr)
              constraint       search          decision         model
              effect           error           rule             error
```

So we can ask more than "is LoRA better?" We can ask *which kind* of error each adaptation removes, and whether it removes the same kind in Kazakh as in Russian.

## Inside the weights

Two further questions look at the weights themselves (H7 and H8 in [HYPOTHESES.md](HYPOTHESES.md)):

- **Where does 4-bit damage land?** On parallel Kazakh–Russian sentences, we measure how much of the NF4 quantization error each language's activations actually feel, layer by layer. We bound how much of it a rank-r adapter could ever repair (Eckart–Young), and compare that bound with what QLoRA repairs in practice.
- **Is few-shot an implicit LoRA?** Context in a transformer block equals a rank-1 change of the MLP weights (Dherin et al., 2025). We compare the subspace of these implicit updates with the update LoRA learns.

## Setups compared

| Setup | What is adapted | "Seeds" |
|---|---|---|
| Few-shot | k ∈ {3, 5} exemplars in the prompt; weights frozen | 3 exemplar sets |
| LoRA | low-rank adapters on all linear layers, rank r ∈ {8, 32} chosen on validation; bf16 base | 3 training seeds |
| QLoRA | the chosen LoRA setup on an NF4 4-bit base | 3 training seeds |

Base model: Qwen2.5-1.5B-Instruct. Every number in the main table and every efficiency measurement comes from one GPU (RTX 4060 Ti, 8 GB, bf16).

## Data

| Pool | Size | Source | Synthetic |
|---|---|---|---|
| Test | ≥ 150 (target 180) | real complaints, collected and labeled by hand | never |
| Validation | 60–90 | real complaints by authors who are not in the test set | no |
| Train | 600–1500 | synthetic (marked `synthetic=true`) plus real text from sources not used for test or validation | allowed |

- The test set is frozen with the git tag `test-frozen` before the first training run and evaluated once, at the end.
- Splits are made by `author_group`, so one author never appears in two splits.
- Each source feeds either evaluation or training, never both ([data sources](docs/data_sources.md)).
- Columns and file rules: [data/README.md](data/README.md). Labeling rules with ambiguous cases: [docs/labeling_guide.md](docs/labeling_guide.md).

## Repository layout

```
HYPOTHESES.md            preregistered questions, hypotheses and analysis plan
schema/labels.json       closed label lists: the single source of truth
fsk/                     Python package: schema, output parsing, scoring
tests/                   unit tests for the scorer
docs/                    labeling guide, hallucination rubric, data sources, compute
data/{test,val,train}/   datasets (data/raw/ stays local and is never committed)
configs/                 one config per reported run
runs/experiment_log.csv  every run, including failed ones
predictions/             saved predictions behind every reported number
scripts/                 entry points: data collection and checks, training, inference, evaluation
```

## Status

- [ ] Hypotheses and label schema committed
- [ ] Data sources checked (robots.txt, terms of use)
- [ ] Test set collected, anonymized, labeled, frozen (`test-frozen`)
- [ ] Validation set collected and labeled
- [ ] Training data generated and checked
- [ ] Few-shot baseline on validation
- [ ] LoRA rank and learning rate chosen on validation
- [ ] Final runs, 3 seeds per setup
- [ ] Single test evaluation
- [ ] Report, slides, one-command demo, link to weights

## Reproducing

Scorer tests (standard library only):

```
python -m unittest -v
```

The exact command for every reported number will be listed here, together with seeds, library versions and hardware.

## Privacy

No names, phone numbers, addresses, order numbers or faces enter the repository. They are replaced with `[NAME]`, `[PHONE]`, `[ADDRESS]`, `[ORDER_ID]` and similar placeholders ([labeling guide](docs/labeling_guide.md)). Raw originals stay outside the repository; only their SHA-256 hashes are committed.

## AI use

Draft, to be completed by the author: Claude (Anthropic) was used to plan the study and to draft repository documents and code; Consensus was used for the literature search.
