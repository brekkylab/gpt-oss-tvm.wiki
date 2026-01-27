# TIR-based support for MXFP4

## MXFP4 Quantization
### What is MXFP4?
MXFP4 (Microscaling FP4) is a 4-bit floating-point format where a group of elements shares a single scale factor. This reduces memory footprint while maintaining reasonable precision for inference.

For more details, see [OCP Microscaling Formats Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).

### MXFP4 TIR Implementation
#### Original _**gpt-oss**_ Approach
In the original PyTorch implementation ([`gpt_oss/torch/weights.py`](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py)), MXFP4 weights are dequantized at load time and stored in memory as BF16 tensors:

```python
def _get_mxfp4_tensor(self, blocks_name, scales_name, *, dtype=torch.bfloat16, ...):
    # ...
    out = torch.empty(rows_total, B * 2, dtype=dtype, device=blocks.device)  # BF16 allocation
    
    for r0 in range(0, rows_total, rows_per_chunk):
        # Dequantize and store to `out`
        sub[:, 0::2] = lut[idx_lo]
        sub[:, 1::2] = lut[idx_hi]
        torch.ldexp(sub, exp, out=sub)
    
    return out  # Returns dequantized BF16 tensor
```

This approach defeats the purpose of quantization; the weights reside in memory as full BF16 tensors, eliminating any memory savings from MXFP4.

For proper memory efficiency, weights should:
1. Remain in quantized (4-bit) form in memory
2. Be dequantized 'on-the-fly' just before computation

#### Our Approach

First, we implemented a TIR-based dequantization kernel (`__dequantize_mxfp4_weight`) that replaced the Python loop with an optimized GPU kernel:

```python
# in __dequantize_mxfp4_weight()
@T.prim_func(private=True)
def dequant_kernel(blocks_handle, scales_handle, lut_handle, out_handle):
    # Shared memory for LUT and scales
    lut_shared = T.alloc_buffer((16,), out_dtype, scope="shared")
    scale_shared = T.alloc_buffer((rows_per_block,), "float32", scope="shared")

    # Load LUT and scales to shared memory
    lut_shared[vlocal] = lut_buf[vlocal]
    scale_shared[local_row] = T.exp2(T.cast(scales_buf[vi, 0], "float32"))

    # Dequantize using shared memory
    out_buf[vi, 2*vj] = lut_shared[idx_low] * ldexp_scale
    out_buf[vi, 2*vj + 1] = lut_shared[idx_high] * ldexp_scale
```

We obtain improved performance compared to Python-based dequantization, but not that sufficient.
There is still a bottleneck; the dequantized tensor is written to global memory and then read again by the subsequent `matmul` operation.

### Operator Fusion
#### Dequantization-fused Einsum
To eliminate the bottleneck, we fused the dequantization directly into the einsum operation (`run_einsum`). The weight is dequantized on-the-fly within the computation loop, never materializing the full BF16 tensor in global memory:

```python
# in run_einsum()
@T.prim_func(private=True)
def _einsum_fused(x_handle, e_indices, blocks, scales, bias, lut_buf, out_handle):
    for s, r, c in T.grid(seq_len, experts_per_token, out_features):
        with T.block("compute_fused_einsum"):
            sum_buffer[0] = T.cast(bias[e_idx, out_idx], einsum_dtype)
            
            for in_idx in T.serial(in_features):
                # Compute indices on-the-fly
                group_idx = in_idx // 32
                byte_idx = (in_idx % 32) // 2
                is_high = (in_idx % 32) % 2
                
                # Dequantize in registers (no global memory write)
                scale_val = T.cast(scales[e_idx, out_idx, group_idx], "int32") - 127
                ldexp_scale = T.exp2(T.cast(scale_val, "float32"))
                
                block_val = blocks[e_idx, out_idx, group_idx, byte_idx]
                shift_amount = T.cast(is_high * 4, "uint8")
                nibble_idx = T.cast((block_val >> shift_amount) & T.uint8(0x0F), "int64")
                
                # Accumulate directly
                sum_buffer[0] += x[...] * lut_buf[nibble_idx] * ldexp_scale
            
            out[seq_idx, expert_rank, out_idx] = sum_buffer[0]
```

With this, we keep weights in MXFP4 format in global memory and perform dequantization at the register level during computation, eliminating intermediate BF16 tensors and reducing global memory bandwidth usage.


#### Comparison

| Stage | Implementation | Memory State | Performance |
|-------|----------------|--------------|-------------|
| PyTorch original | `_get_mxfp4_tensor` | Dequantized to BF16 at load time → stored in memory | No memory savings from quantization |
| TIR Dequantize | `__dequantize_mxfp4_weight` | Separate TIR op → writes to global memory | Faster than Python, still have overhead |
| Fused Einsum | `run_einsum` with on-the-fly dequant | Quantized in memory, dequantized in registers | Memory efficient + faster |
