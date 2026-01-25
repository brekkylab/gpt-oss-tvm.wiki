# Attention & Sliding Window

This page covers:
- TVM's attention calculation structure, its shortcomings, and how to improve it
- Techniques for applying a pre-trained attention sink

## Attention Structure of TVM

### SelfAttention & CrossAttention

There are two main methods for calculating Attention in TVM, and depending on the situation, either one or a combination of both can be used.

- `SelfAttention`: The value calculated by applying the Attention formula $\text{softmax}({Q^T}{K}) \cdot {V}$ to the Q, K, and V values ​​**all derived from the input sequence**
- `CrossAttention`: The value calculated by applying the Attention formula $\text{softmax}({Q^T}{K}) \cdot {V}$ to the input sequence Q and **the K, V values from KV cache**

> [!NOTE]
> `CrossAttention` here can differ from the widely used 'cross attention' in that the sequence from which Q originates and the sequence from which K and V originate ultimately form a single sequence.

SelfAttention is computed over a lower-triangular region, with a causal mask applied to preserve temporal causality.
This means that, for any given token, the model can only attend to tokens that appear earlier in the sequence.  
In contrast, CrossAttention is computed over a rectangular region, as it attends exclusively to information from a previously processed sequence.

These two attention mechanisms are applied depending on the LLM execution scenario:

- Initial Prefill: Only `SelfAttention` is computed for the prefill sequence.

- Each Decode Step: `CrossAttention` is applied for each newly generated token, attending to the previously processed sequence.

- Subsequent Prefill (Extend): `SelfAttention` is computed for the new prefill sequence, and `CrossAttention` is computed against the previous sequence. The two results are then merged using their LogSumExp (LSE) values.
Alternatively, both computations may be performed in-place into a single output buffer.

### Sliding window attention(SWA) in TVM

When you use LLM with TVM & MLC LLM, you can give `sliding_window_size` in model configs to configure model to use SWA.

And you can apply _per-layer_ SWA by providing a sequence of `AttnKind` values(`"mha"` or `"mha_sliding"`) ​​instead of just one value when initializing the KV cache.  
_(You can find this in Gemma 3 model.)_
```python
class Gemma3LanguageModel(nn.Module):
    ...

    def create_paged_kv_cache(...)
        return PagedKVCache.create_generic(
            attn_kind=[
                (
                    "mha_sliding"
                    if ((i + 1) % self.config.text_config.sliding_window_pattern)
                    else "mha"
                )
                for i in range(self.num_hidden_layers)
            ],
            ...
        )
```

## Limitations of TVM's Attention computation
### Considering sliding window size in `SelfAttention`

### Hard-coded values in Per-layer SWA


## Our improvement
https://github.com/brekkylab/gpt-oss-tvm/blob/main/tvm_fix.patch

## [[Sink Token Workaround (LSE + Sigmoid) | Sink-Token-Workaround]]