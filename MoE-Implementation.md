# Mixture-of-Experts (MoE)
## MoE in _**gpt-oss**_
_**gpt-oss**_ leverages MoE architecture to reduce the number of active parameters needed to process input.

Here you can see the MoE configurations of _**gpt-oss**_:

Model | Layers | Total Params | Active Params Per Token | Total Experts | Active Experts Per Token | Context Length
-- | -- | -- | -- | -- | -- | --
gpt-oss-120b | 36 | 117B | 5.1B | 128 | 4 | 128k
gpt-oss-20b | 24 | 21B | 3.6B | 32 | 4 | 128k

Reference: [Introducing gpt-oss](https://openai.com/index/introducing-gpt-oss/) ([OpenAI News - Product](https://openai.com/news/product-releases/))

## TIR-based MoE Einsum
MoE einsum uses the fused MXFP4 dequantization described in [MXFP4 Quantization](#tir-mxfp4). Expert routing indices and weights are passed to the kernel, which performs dequantization and accumulation in a single pass.

## Gating Network Implementation
Gating logic follows the same behavior as MLC-LLM's implementation. Expert outputs are weighted and summed using a local buffer for accumulation.

## Comparison with Standard TVM Approaches

MLC-LLM provides MoE utilities (`moe_matmul.py`, `moe_misc.py`) with a different design:

| | MLC-LLM | This implementation |
|---|---|---|
| Expert indexing | `indptr` array (cumsum-based) | Direct `expert_indices` |
| Batching | Group tokens by expert → batched GEMM | Per-token einsum |
| Dequantization | Separate `dequantize_gemv` | Fused into einsum |

MLC-LLM groups tokens assigned to the same expert together, enabling batched matrix operations. This implementation instead processes each token independently with direct expert indexing, prioritizing a faithful port of the gpt-oss reference.