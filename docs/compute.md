# How compute is measured

The research question asks for quality *per unit of compute*. Compute is measured in two ways: analytically in FLOPs, and empirically on one GPU. The two can disagree, and the disagreement is itself a result (H6c).

Model constants for Qwen2.5-1.5B-Instruct, from its `config.json`:

| Constant | Value |
|---|---|
| hidden size d | 1536 |
| MLP size | 8960 |
| layers n_layer | 28 |
| attention heads / key-value heads | 12 / 2, head dimension 128 |
| vocabulary | 151,936; input and output embeddings are tied |
| all parameters | 1,543,714,304 |
| embedding parameters | 151,936 × 1536 = 233,373,696 (15.1%) |
| non-embedding parameters N | ≈ 1.310 × 10⁹ |

## 1. Training

One forward pass over T tokens costs about 2·N·T FLOPs. LoRA training needs the forward pass and the gradients with respect to activations (another 2·N·T). It does not need gradients for the frozen weights, and the adapters' own gradients are negligible. So:

  C_train ≈ 4 · N · T_train

T_train counts every token processed in training, prompt tokens included: masking the prompt in the loss saves no compute. Gradient checkpointing repeats the forward pass, which raises the factor from 4 to 6.

## 2. Inference

One request with L_in input and L_out output tokens costs about

  C_req ≈ 2 · N · (L_in + L_out) + attention term.

Per token, attention adds about 2 · n_layer · n_ctx · d FLOPs (Kaplan et al., 2020). Relative to 2N, that is n_ctx · n_layer · d / N ≈ n_ctx / 30,467. At a 2,000-token context this adds about 6.6%.

## 3. Break-even

All setups share the instruction and the complaint. Few-shot adds an exemplar block of ΔL tokens and trains nothing; LoRA trains once. If both produce outputs of similar length, LoRA's training pays for itself after

  R* = C_train / (C_req,FS − C_req,LoRA) ≈ 4·N·T_train / (2·N·ΔL) = 2 · T_train / ΔL

requests (3 · T_train / ΔL with gradient checkpointing). N cancels: to first order, R* does not depend on the model's size.

### Why token fertility cancels too

Let a language need f tokens per word, and let both the training data and the exemplars be in that language. Then T_train = f · W_train and ΔL = f · W_ex, so

  R* = 2 · W_train / W_ex.

The token tax raises the cost of both setups by the same factor, so it does not change which one wins in the long run. Two effects break this invariance:
1. the attention term, which grows with the length of the exemplar block;
2. a language mismatch between the training data and the exemplars.

### Limitation

With prefix caching, the key-value cache of the shared exemplar block is computed once and reused. ΔL then almost disappears from C_req, and LoRA may never pay off in FLOPs. We report R* without prefix caching and state this limitation.

## 4. Memory arithmetic

| | Formula | Value |
|---|---|---|
| bf16 weights | 1,543,714,304 × 2 bytes | 3.09 GB |
| NF4 linear weights | 1.310 × 10⁹ × (4 + 0.127) bits / 8 | 0.68 GB |
| bf16 embeddings (not quantized) | 233,373,696 × 2 bytes | 0.47 GB |
| NF4 model in total | | 1.14 GB |
| Ratio bf16 / NF4 | | 2.70 |

0.127 bits per parameter is the overhead of block-wise scales with double quantization: block size 64, second-level block size 256 (Dettmers et al., 2023). GB means 10⁹ bytes. Biases and norm weights stay in bf16 and add under 1 MB.

## 5. LoRA trainable parameters

An adapter on a d_in × d_out matrix adds r · (d_in + d_out) parameters.

| Projection | d_in → d_out | Per layer |
|---|---|---|
| q | 1536 → 1536 | 3072 r |
| k | 1536 → 256 | 1792 r |
| v | 1536 → 256 | 1792 r |
| o | 1536 → 1536 | 3072 r |
| gate | 1536 → 8960 | 10,496 r |
| up | 1536 → 8960 | 10,496 r |
| down | 8960 → 1536 | 10,496 r |
| **Sum** | | **41,216 r** |

Over 28 layers that is 1,154,048 · r:

| Rank | Trainable parameters | Share of the base model |
|---|---|---|
| r = 8 | 9,232,384 | 0.60% |
| r = 32 | 36,929,536 | 2.39% |

## 6. Measurement protocol

- Every efficiency number comes from the RTX 4060 Ti 8 GB with bf16 compute.
- **Training time:** wall clock of the training loop, excluding model loading.
- **Peak memory:** `torch.cuda.max_memory_allocated()`, reset before each phase.
- **Latency:** batch size 1, 5 warm-up requests, then every test complaint. `torch.cuda.synchronize()` before and after each request. Median and 90th percentile are reported.
- **Weight memory:** `torch.cuda.memory_allocated()` right after loading.
