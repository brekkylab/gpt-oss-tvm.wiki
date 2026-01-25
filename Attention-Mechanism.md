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

### Limitations of TVM's Attention computation

### [[Sink Token Workaround (LSE + Sigmoid) | Sink-Token-Workaround]]