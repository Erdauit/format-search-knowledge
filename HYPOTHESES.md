# Preregistration: questions, hypotheses, analysis plan

**Status: preregistered.** This file is binding from its commit tagged `preregistered` (2026-12-20), made before the selection on validation and before any test evaluation. Two earlier training runs, LoRA and QLoRA with r = 8, η = 1e-4, seed 0 on the synthetic pool, measured time and memory for H5(b, c); they saw no validation or test complaint, and they serve as the runs of that grid point. After the tag, changes are not made silently: each one goes into the [Deviations](#8-deviations) section with a date and a reason.

## 1. Research question

> Which adaptation of an LLM with at most 1.5B parameters (few-shot prompting, LoRA, or LoRA on a 4-bit quantized base, QLoRA) gives the best extraction quality per unit of compute on real customer complaints written in Kazakh, Russian, or a mix of both?

Sub-questions:

- **RQ1. Main comparison.** Does LoRA beat few-shot prompting on real complaints, and by how much?
- **RQ2. Error anatomy.** How much of each setup's error comes from output format, from decoding search, from the decision rule, and from the model's own knowledge? Does the split differ between Kazakh, Russian and mixed complaints?
- **RQ3. Decoding instead of training.** What does grammar-constrained decoding cost or gain? How much of LoRA's advantage can exact decoding over the 819 valid answers recover with no training at all?
- **RQ4. 4-bit at small scale.** What do NF4 base weights cost at 1.5B parameters in quality, memory and time, compared with what the arithmetic predicts?
- **RQ5. Compute economics.** After how many requests does training pay for itself? Does the higher token count of Kazakh text change that?
- **RQ6. Where 4-bit damage lands.** Is the NF4 quantization error, as the model's own activations feel it, larger for Kazakh than for Russian? In which layers? How much of it can a rank-r adapter repair, in theory and in practice?
- **RQ7. Is few-shot an implicit LoRA?** Do the weight updates implied by the few-shot exemplars point in the same directions as the updates LoRA learns?

## 2. Setups

### Shared by all setups

- **Base model:** Qwen2.5-1.5B-Instruct with its chat template.
- **One instruction for everyone:** the task description, the allowed values of every field, and the output format. Few-shot adds k exemplars after it; LoRA and QLoRA add nothing. The only difference between the setups is therefore "exemplars in the prompt" versus "adapted weights", and the prompt-length difference ΔL equals the length of the exemplar block.
- **Decoding:** greedy, `max_new_tokens = 256`, the same stopping rule everywhere.
- **Hardware:** RTX 4060 Ti 8 GB, bf16, for every run in the main table and every efficiency number. Kaggle T4 GPUs (fp16 only) are used only for accuracy-only ablations, and their numbers are never mixed into the main table.

### Few-shot (FS)

- k ∈ {3, 5}, chosen on validation.
- The three "seeds" are three exemplar sets drawn from the synthetic training pool with seeds 0, 1, 2. Each set contains at least one Kazakh, one Russian and one mixed example. Exemplars never come from validation or test, and never from KazSAnDRA: its labels are a model's, often ambiguous, and it has no Russian.

### LoRA

- Adapters on all seven linear projections (q, k, v, o, gate, up, down) of all 28 layers; dropout 0.05; no bias.
- Scaling α = 2r. Rank r ∈ {8, 32} and learning rate η ∈ {1e-4, 3e-4} are chosen together on validation by average field exact match (4 runs, seed 0).
- *Why η is tuned per rank.* Adam normalizes the gradient's magnitude, so the step that ΔW = (α/r)·B·A takes in one update grows with the product (α/r)·η, to first order. Comparing ranks at one fixed η would compare effective step sizes as much as ranks; tuning η per rank removes that confound. Rejected alternative: rsLoRA scaling α/√r with a single η.
- **Loss:** token-level cross-entropy on the target only (JSON line, blank line, reply); prompt tokens are masked:

  L(θ) = −(1/|T|) · Σ_{t ∈ T} log p_θ(y_t | x, y_<t),  where T is the set of target positions.

- **Training pool**, chosen on validation after r and η: the 720 synthetic complaints alone, or together with the 151 KazSAnDRA marketplace reviews (real Kazakh text, labels and replies by a model; [docs/kazsandra_labeling.md](docs/kazsandra_labeling.md)). One extra run (seed 0) with the chosen r and η; the same criterion as for r and η. The joint pool is chosen only if it scores higher; on a tie the synthetic pool stays. The Kazakh-group scores of both runs are reported as well, descriptively. QLoRA uses the chosen pool.
- Every LoRA and QLoRA run uses the same number of optimizer steps, 180 (two epochs of the synthetic pool), whichever pool it trains on, so pools are compared at equal compute. AdamW with a cosine schedule and 5% warm-up. Batch size, steps and maximum length are fixed in `configs/` before the final runs.
- Final runs use seeds 0, 1, 2.

### QLoRA

The chosen LoRA setup (r, α, η, steps) on an NF4 base with double quantization and bf16 compute. Embeddings and the tied output layer stay in bf16.

### Decoders

All four decoders are applied to every model. `free` is the decoder of the main comparison, as the assignment defines it; the other three are analyses.

| Decoder | Definition |
|---|---|
| `free` | Greedy generation; the output is parsed by `fsk.scoring.parse_output`. |
| `cd` | Greedy decoding with a prefix-trie mask that only allows the 819 canonical answer strings; the reply is then generated freely. |
| `map` | ŷ = argmax over the 819 answers y of log p(y \| x). Length normalization (sum or mean of token log-probabilities) is chosen on validation. |
| `mbr` | For each field k: ŷ_k = argmax_v Σ_{y : y_k = v} q(y \| x), where q is p restricted to the 819 answers and renormalized. |

*Why `mbr` is the right rule for our metric.* The score of a prediction is Score(ŷ, y) = ¼ Σ_k 1[ŷ_k = y_k]. Under the model's distribution q, its expected value is E_q[Score] = ¼ Σ_k q(y_k = ŷ_k | x). Each term depends only on its own field, so the maximum is reached by maximizing each term separately: the per-field marginal argmax. The joint argmax (`map`) maximizes q(y = ŷ | x), which is optimal for "all four fields correct", a different metric.

**Error decomposition.** With s_d the average score of decoder d, this identity holds exactly:

```
1 − s_free = (s_cd − s_free) + (s_map − s_cd) + (s_mbr − s_map) + (1 − s_mbr)
              constraint       search          decision         model
              effect           error           rule             error
```

Individual terms can be negative. For example, s_cd − s_free < 0 is the "constraint tax" (Ray, 2026).

## 3. Metrics

- **Per-example score:** s_i = ¼ Σ_k 1[ŷ_ik = y_ik] over the four fields. An invalid output scores 0 on every field. An output is valid when its first JSON object parses and contains all four keys. Values are normalized (lowercased, stripped, runs of spaces or hyphens become `_`); a value outside the closed list is wrong. Implementation: [fsk/scoring.py](fsk/scoring.py).
- **Primary metric:** average field exact match, mean_i s_i.
- **Secondary metrics:**
  - valid-JSON rate p and accuracy among valid outputs c, so that mean s = p·c;
  - accuracy per field;
  - field-hallucination rate: among fields whose gold value is "not stated" (`product = unknown`, `customer_request = none`), the share where the model asserts a specific value;
  - reply-hallucination rate (blind manual annotation, [rubric](docs/hallucination_rubric.md)) and reply-language error rate;
  - trainable parameters, training time, peak GPU memory in training and inference;
  - latency per request: batch size 1, after 5 warm-up requests, median and 90th percentile over the test set.
- **Mass on valid answers:** P_valid(x) = Σ_{y ∈ Y} p(y | x) over the 819 canonical answers, and its deficit D(x) = −log P_valid(x) in nats. D measures how much of the output format a model has learned.

## 4. Hypotheses

H1 is the confirmatory hypothesis. H2–H8 are preregistered but exploratory: they are reported with confidence intervals and without a claim of correction for multiple comparisons.

**H1. Main comparison.** LoRA (chosen setup, `free` decoder) beats few-shot (`free` decoder) on average field exact match.
*Supported if* the 95% paired bootstrap CI of Δ = mean(s_LoRA) − mean(s_FS) lies above 0.

**H2. Error anatomy by language.** For few-shot, model error makes up a larger share of the total error on Kazakh than on Russian complaints (language groups by main language, §5): (1 − s_mbr) / (1 − s_free) is larger for Kazakh than for Russian. As a consequence, LoRA's gain over few-shot is smaller on Kazakh than on Russian.
*Supported if* both point estimates go in the predicted direction and the bootstrap CI of Δ_ru − Δ_kk lies above 0. With about 55–60 Kazakh and 90 Russian test complaints, wide intervals are expected and will be reported as they are.

**H3. The constraint tax depends on the adaptation.** Constrained decoding lowers few-shot accuracy (s_cd − s_free < 0, CI below 0), replicating Ray (2026) and Chavan (2026) on our task. It changes LoRA accuracy by less than 2 percentage points. Within few-shot, the per-example tax (s_free,i − s_cd,i) grows with the deficit D(x_i).
*Supported if* all three hold; the last one is tested with a bootstrap CI of Spearman's ρ above 0.

**H4. Decoding as adaptation.** Few-shot with `mbr` decoding recovers at least a third of the gap between few-shot and LoRA, with no training:
G = (s_FS,mbr − s_FS,free) / (s_LoRA,free − s_FS,free) ≥ 1/3.
*Evaluated only if* H1 holds, since otherwise the gap is not positive. Reported with a bootstrap CI.

**H5. QLoRA at 1.5B.**
(a) QLoRA scores below LoRA, and the loss is larger on Kazakh than on Russian. Quantization is reported to hurt lower-resource languages more (Marchisio et al., 2024; to verify before citing).
(b) The weight-memory ratio bf16 / NF4 is about 2.7 (within ±10%), not 4, because the embeddings (15% of all parameters) stay in bf16. The ratio of peak training memory is smaller still, because activations do not shrink.
(c) QLoRA trains more slowly than LoRA.
*Consequence if (a)–(c) hold:* on an 8 GB GPU, where bf16 LoRA at 1.5B already fits, QLoRA is dominated on the quality–compute frontier.

**H6. Tokens and cost.**
(a) Qwen2.5's tokenizer needs more tokens for Kazakh than for the same content in Russian: the fertility ratio f_kk / f_ru on parallel FLORES-200 sentences (kaz_Cyrl, rus_Cyrl) is above 1.
(b) Within the test set, tokens per word is negatively associated with the few-shot score s_i (slope < 0), replicating the token-tax finding (Lundin et al., 2026) at the level of single examples.
(c) The break-even point measured in GPU time is more than 3× later than the one computed from FLOPs. Prefilling the exemplars is compute-bound and fast, while latency is dominated by memory-bound decoding. Definitions: [docs/compute.md](docs/compute.md).

**H7. Where 4-bit damage lands.** Measured on parallel sentences, so that only the language changes: FLORES+ (kaz_Cyrl and rus_Cyrl), or KazParC if FLORES+ is not available. Never on test or validation complaints. For every linear layer, E = W − Q_NF4(W) is the quantization error, and x is the layer's input on a given text.
(a) *End to end.* The per-sentence sum of KL(p_bf16 ‖ p_NF4) over next-token distributions is larger for a Kazakh sentence than for its Russian translation.
*Supported if* the paired bootstrap CI of the difference lies above 0. Per-token KL is reported too, because Kazakh needs more tokens for the same content.
(b) *By layer.* For each of the 196 linear layers, ρ = mean over tokens of ‖E·x‖ / ‖W·x‖, separately per language, with paired CIs. This is an exploratory map of where the gap appears.
(c) *Mechanism.* Two published accounts disagree: heavy activation tails (outliers) versus distributed low-magnitude representations. NF4 uses no calibration data, so calibration cannot explain a gap here. If Kazakh has heavier per-channel tails (max|x| / rms) together with larger ρ, that supports the outlier account; larger ρ with equal or lighter tails favours the other one.
(d) *Repair bound.* With X the stacked inputs of a layer, the activation-weighted error is ‖X·Eᵀ‖²_F. The smallest error left after the best rank-r correction Δ is Σ_{i>r} σᵢ²(X·Eᵀ) (Eckart–Young). So f_r = Σ_{i≤r} σᵢ² / Σ_i σᵢ² is the largest share of the damage a rank-r adapter could remove. We report f_8 and f_32 per layer and language, and predict f_r is higher in layers with massive outlier channels. The trained adapters' actual repair is 1 − ‖X·(ΔW_Q − ΔW_L − E)ᵀ‖² / ‖X·Eᵀ‖², where ΔW_Q and ΔW_L are the QLoRA and LoRA updates. It is compared with the same quantity with ΔW_Q − ΔW_L replaced by the difference of two LoRA seeds.
(e) *Link to behaviour.* The per-language QLoRA − LoRA accuracy gap on the test set (H5a) has the same sign as the KL gap in (a). Descriptive.

**H8. Is few-shot an implicit LoRA?** Dherin et al. (2025) show that adding context to a transformer block equals a rank-1 change of the MLP's input matrix: W·(a + δ) = (W + W·δ·aᵀ / ‖a‖²)·a. Here a is the MLP input at a token without the exemplars, and a + δ is the same input with them. For each layer and for `gate_proj` and `up_proj`, we stack these implicit rank-1 updates over the answer tokens of validation complaints (teacher-forced with the gold answer). We then compare their top-r singular subspaces with those of the LoRA update B·A of the same matrix, by principal angles: overlap = ‖U_ICLᵀ·U_LoRA‖²_F / r.
*Prediction:* the overlap exceeds the random-subspace baseline r/d in at least some layers, and is higher for Russian than for Kazakh complaints. This is exploratory and high-risk, and it is reported whatever the outcome.

## 5. Analysis plan

- **One test evaluation.** All setups × all decoders × all seeds run in a single pass, after the configs are frozen and a final addendum to this file is committed. Every prediction is saved under `predictions/`.
- **Seeds.** For each setup, the per-example score is averaged over its three seeds: s̄_i. The main CI is a paired bootstrap over test complaints on d_i = s̄_i(LoRA) − s̄_i(FS), with B = 10,000 resamples, 95% percentile interval, and bootstrap seed 20261212. We also report mean ± standard deviation over the three seeds for each setup, and Δ for each seed pair.
- **Robustness.** A two-level bootstrap: resample complaints, and within each iteration resample each setup's three seeds with replacement.
- **Set sizes.** The test set has at least 150 complaints. Validation gets the rest, at most 60: n − 150 complaints when n < 210 are kept, set by `scripts/split.py` before the split. The 20 calibration complaints are always in validation.
- **Language groups.** Every comparison of Kazakh and Russian complaints (H2, H5(a), H8, subgroups) uses the main language. Kazakh means `kk`, plus `mixed` with `main_language = kk`. Russian means `ru`, plus `mixed` with `main_language = ru`. Most Kazakh posts mix in Russian words such as заказ or доставка, so pure `kk` is too rare to compare: a trial split on provisional labels gave 13 such test complaints. That trial used no model outputs. The three-way split `kk` / `ru` / `mixed` is reported descriptively.
- **Subgroups.** The same bootstrap within language group (Kazakh, Russian), problem type, and clear versus ambiguous complaints.
- **Ratios.** G (H4) and the error shares (H2) get bootstrap CIs; a ratio is interpreted only if the CI of its denominator excludes 0.
- **Labels.** I labeled the real complaints myself using the [labeling guide](docs/labeling_guide.md#double-annotation-and-agreement). Claude Chat helped with coding, data-related work, and writing the project text; it did not label the complaints.
- **Expected precision.** The CI half-width is about 1.96 · sd(d) / √n. sd(d) is estimated on validation and written into the final addendum before the test evaluation.
- **No exclusions after freezing.** A labeling error found after the test is frozen is described in the error analysis, not fixed.
- **Weight-level analyses.** H7 uses only the parallel corpus and H8 only validation complaints, so both may run before the single test evaluation. Only H7(e) touches test results.

## 6. Predictions from arithmetic

Checked against measurements in the report. Derivations: [docs/compute.md](docs/compute.md).

| Quantity | Prediction | Measured by |
|---|---|---|
| Trainable parameters, r = 8 | 9,232,384 (0.60% of 1,543,714,304) | `print_trainable_parameters()` |
| Trainable parameters, r = 32 | 36,929,536 (2.39%) | same |
| Weight memory, bf16 | 3.09 GB | `torch.cuda.memory_allocated()` after loading |
| Weight memory, NF4 | 1.14 GB (ratio 2.70) | same |
| Peak training memory, LoRA / QLoRA | ratio below 2.70 | `torch.cuda.max_memory_allocated()` |
| Break-even requests | R* ≈ 2·T_train / ΔL (3·T_train / ΔL with gradient checkpointing) | token counts of the real training set and exemplars |
| CI half-width, main comparison | 1.96 · sd(d) / √n | width of the realized CI |

## 7. Negative results we expect may appear

At least one of these will be reported, whatever the outcome:

- QLoRA buys nothing on an 8 GB GPU at 1.5B parameters (H5).
- Rank 32 is no better than rank 8.
- Constrained decoding hurts few-shot accuracy (H3).
- Synthetic training data transfers poorly to real mixed-language complaints.

## 8. Deviations

- **Test and validation frozen by hash (2026-12-20).** The complaint data stay off the public repository, which holds code only. The commit tagged `test-frozen` records the SHA-256 of the two files instead: `data/test/test.csv` (150 complaints) `efab8316b37652566179e417e6838fac0c448a597df7726994e9b813a61011ad`, `data/val/val.csv` (45 complaints) `a30d8378ff776c5cdafbc846ebe264e88ed45dc66b67353aaecc6f35185aadd5`. Links from this file to `docs/` point to files kept with the data.
- **Final addendum: configurations frozen on validation (2026-12-20, before any test evaluation).** Chosen by the rules above (`scripts/select_config.py`, which wrote `runs/selection.json`): few-shot k = 3 (validation `free` score averaged over the three exemplar sets: 0.557, against 0.556 for k = 5); LoRA and QLoRA r = 32, η = 3·10⁻⁴ (0.778; the other grid points 0.711–0.756); training pool synthetic + KazSAnDRA (0.789, against 0.778 for synthetic only); MAP with the summed log-probability (0.617, against 0.613 for the mean). Final runs: few-shot with exemplar sets 0–2, LoRA and QLoRA with seeds 0–2, 180 steps each. On validation Δ = 0.231 with sd(d) = 0.202 (LoRA seed 0 against few-shot k = 3 averaged over its three exemplar sets), so the expected half-width of the main interval on 150 test complaints is about 1.96 · 0.202 / √150 ≈ 0.032. The test is evaluated once, by `scripts/run_test.py`.
- **`cd` stops after the answer line (2026-12-20, after the tag, before any test evaluation).** The constrained decoder no longer generates the reply that follows its answer: no metric uses that reply (reply metrics use `free`), and it took about a third of the evaluation time. The answer itself is unchanged. The first validation run (LoRA, r = 8, η = 1e-4, seed 0) still generated it.
- **Selection details, fixed before any validation result (2026-12-20).** The score is the mean field exact match of `free` on validation. k is chosen by the mean over the three exemplar seeds. Ties go to the smaller k, the smaller r, the smaller η and the synthetic pool. The `map` length normalization is the one with the higher validation score averaged over the chosen few-shot runs (three seeds) and the chosen LoRA run; a tie goes to the sum. The seed-0 LoRA run of the chosen pool is the first of the three final LoRA runs. The procedure is `scripts/select_config.py`, which writes `runs/selection.json` before the final runs start.
- **Labels of the real complaints (2026-12-20).** I labeled the real complaints myself using the guide and applied the scope rules before the split and test freeze. Claude Chat helped with coding, data-related work, and writing the project text; it did not label the complaints.
- **H7 corpus (2026-12-16).** H7 uses the FLORES-200 release (NLLB, `devtest`, 1012 sentence pairs; CC BY-SA 4.0), the same corpus H6(a) names, instead of FLORES+. FLORES+ continues the same sentences with corrections but is gated behind accepting terms on Hugging Face. Decided before the full H7 run.
- **H7 measurement details, fixed before the full run (2026-12-16).** These specify the plan and do not change a hypothesis. Each sentence follows the same prefix `<|im_start|>user\n`, as a complaint does in the real prompt, and every statistic uses the sentence's own tokens only. KL uses the positions whose input and target are both sentence tokens, with both output layers in float32. Its numerical floor is the KL between two bf16 runs that differ only in batch size, and the NLL of the true next token is reported beside it. Why the prefix: in a trial run on the first 24 pairs, the first sentence token sat at position 0, where Qwen puts its attention-sink activations, and shorter Russian sentences gave that token more weight. That trial and a second one on 64 pairs only tested the script. Both showed a larger KL for Kazakh, with and without the prefix.

- **Exploratory addendum: model size and tokenizers (2026-12-20, after the test evaluation, before any run of a second model).** Not preregistered; reported as exploratory. The assignment caps the model at 1.5B parameters, so the check goes down in size, not up, and no Kazakh LLM of at most 1.5B parameters is usable (ISSAI's smallest Kazakh chat model has 4B; the smaller Kazakh models on Hugging Face are gated, unused and mostly Kazakh-only).
  - *Scale.* Qwen2.5-0.5B-Instruct (revision `7ae557604adf67be50417f59c2c2f167def9a775`) has the same tokenizer, chat template and instruction as the 1.5B model, so only the size changes. Settings are the frozen 1.5B choices, not re-tuned: few-shot k = 3 with exemplar set 0; LoRA and QLoRA with r = 32, α = 64, η = 3·10⁻⁴, the synthetic + KazSAnDRA pool, 180 steps, training seed 0; all four decoders; the 150 test complaints, evaluated once (`scripts/run_scale.py`). One seed per setup for lack of time, so intervals cover complaints only. Predictions: (a) the LoRA − few-shot gain in `free` is at least as large at 0.5B as at 1.5B (+0.222); (b) LoRA at 0.5B scores above few-shot at 1.5B; (c) the 4-bit shift between LoRA and QLoRA of the same seed, as the KL between their answer distributions q, is larger at 0.5B than at 1.5B, on both languages.
  - *Tokenizers.* On the FLORES-200 `devtest` pairs of H6(a), the tokens-per-word ratio f_kk / f_ru for three tokenizers: Qwen2.5 (ours), Qwen3.5 (`Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17`) and ISSAI's Kazakh-extended Qwen3.5 tokenizer (`issai/Qwen3.5-4B-Kazakh-OptimizedTokenizer`, revision `cfc138fb30d63fdd5d233d2c8f2668994524cf22`). Tokenizer files only, no weights. Prediction: (d) the ratio falls from Qwen2.5 to Qwen3.5 and falls again with the Kazakh extension.

## References these hypotheses build on

Verify every number in the original paper before citing it in the report.

- Hu et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models.
- Dettmers et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs.
- Liu et al. (2022). Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning.
- Kaplan et al. (2020). Scaling Laws for Neural Language Models (FLOP accounting).
- Stahlberg & Byrne (2019). On NMT Search Errors and Model Errors: Cat Got Your Tongue?
- Kumar & Byrne (2004). Minimum Bayes-Risk Decoding for Statistical Machine Translation.
- Ray (2026). The Constraint Tax. arXiv:2605.26128.
- Chavan (2026). Constrained Decoding Eliminates Structural Failures in Small LLMs but Reveals a Scale-Dependent Semantic Gap. arXiv:2609.23742.
- Lundin et al. (2026). The Token Tax: Systematic Bias in Multilingual Tokenization.
- Marchisio et al. (2024). How Does Quantization Affect Multilingual LLMs? (to verify)
- Dherin et al. (2025). Learning without training: The implicit dynamics of in-context learning. arXiv:2507.16003.
- Eckart & Young (1936). The approximation of one matrix by another of lower rank.
