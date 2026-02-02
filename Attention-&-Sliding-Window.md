# Attention Mechanism

This page covers:
- TVM's attention calculation structure, its shortcomings, and how to improve it
- Techniques for applying a pre-trained attention sink

## Computing attentions in TVM

### `SelfAttention` & `CrossAttention`

There are two main methods for calculating Attention in TVM, and depending on the situation, either one or a combination of both can be used.

- `SelfAttention`: Attention is computed where Q, K, and V are **all derived from the same input sequence**.
- `CrossAttention`: Attention is computed using Q from the current input sequence, and **K and V from the KV cache** (i.e., _a previously processed sequence_).

> [!NOTE]
> `CrossAttention` here can differ from the widely used 'cross attention' in that the sequence from which Q originates and the sequence from which K and V originate ultimately form a single sequence.

`SelfAttention` is computed over a lower-triangular region, with a causal mask applied to preserve temporal causality.
This means that, for any given token, the model can only attend to tokens that appear earlier in the sequence.  
In contrast, `CrossAttention` is computed over a rectangular region, as it attends exclusively to information from a previously processed sequence.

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
In TVM, currently, a sliding window can be applied in `CrossAttention`, but it is not considered in `SelfAttention`.

Simply applying a sliding window can lead to problems with previously presented contexts not being properly considered. Therefore, in many past models, the 'sliding window size' was designed to be quite large, comparable to the 'context window size'. Furthermore, since the contents added through prefill, such as user inputs or tool call results, were not that long, `SelfAttention` rarely needed to process inputs exceeding the 'sliding window size'.

However, with the methodology to mix-use sliding window applied layers and dense layers, as in gpt-oss, the sliding window issue was significantly alleviated, leading to a change to a smaller sliding window size. Furthermore, with the recent rise of agent-centric LLM use cases, the amount of prefilled tokens can easily exceed the 'sliding window size'. Therefore, the application of a sliding window should also be considered in `SelfAttention`.

### Hard-coded values in Per-layer SWA
Additionally, the logic for applying the per-layer sliding window in TVM used hard-coded values ​​for Gemma 3, which was the target model at the time of addition.

## Our improvement
To fix these, TVM itself had to be modified.
Since we want the changes to be explicit compared to the original TVM, we decided to apply a [patch file](https://github.com/brekkylab/gpt-oss-tvm/blob/main/tvm_fix.patch) based on the original TVM to reflect these changes.

We also suggested the changes to the original TVM by a [PR](https://github.com/apache/tvm/pull/18630), too.

### Applying sliding window in `SelfAttention`
For `CrossAttention`, sliding window is applied by adjusting the ranges ​​referenced from the KV Cache, and this is already implemented in TVM.  
However, applying a sliding window in `SelfAttention` requires adding a lower bound to the causal mask, which previously considered only an upper bound(temporal causality), to exclude items outside the sliding window range.

```python
def _causal_mask(causal, row, col, kv_len, qo_len):
    return T.if_then_else(
        causal > 0,
        col < kv_len - qo_len + row + 1,
        col < kv_len,
    )
```

```python
def _causal_mask(causal, row, col, kv_len, qo_len, sliding_window_size=-1):
    lower_bound_condition = T.if_then_else(
        sliding_window_size > 0,
        col >= kv_len - qo_len + row - sliding_window_size + 1,
        True,
    )
    return T.if_then_else(
        causal > 0,
        tir.all(col < kv_len - qo_len + row + 1, lower_bound_condition),
        col < kv_len,
    )
```

The only other modifications are to provide a suitable `sliding_window_size` value for the `_causal_mask()` function.

### Fix to use configurable values
Some hard-coded values being used in the per-layer sliding window logics are found.
- sliding window size: `1024`
- rotary theta: `10000`
- rotary scale: `1`

And some fixes are applied to configure these values ​​for another target models.

## [[Sink Token Workaround (LSE + Sigmoid) | Sink-Token-Workaround]]
The content of this section has been moved to a separate [[document | Sink-Token-Workaround]].