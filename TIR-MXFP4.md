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

#### Our primary implementation

First, we implemented a TIR-based dequantization kernel (`__dequantize_mxfp4_weight`) that replaced the Python loop with an optimized GPU kernel:

<details>
<summary>Code</summary>

```python
    def __dequantize_mxfp4_weight(
        self,
        blocks: nn.Tensor,
        scales: nn.Tensor,
        rows_per_chunk: int | None = None,  # unused, kept for compatibility
    ) -> nn.Tensor:
        """
        remain to compare dequantize logics;
        instead of using this function directly,
        we dequantize MXFP4 in `run_einsum()` function
        """

        if rows_per_chunk is None:
            rows_per_chunk = 16384 * 512
        scales = scales.astype("int32") - 127
        assert blocks.shape[:-1] == scales.shape, f"{blocks.shape=} does not match {scales.shape=}"
        out_dtype = self.dtype

        lut = nn.Tensor.from_const(np.array(FP4_VALUES, dtype=out_dtype))

        *prefix_shape, group_size, bytes_per_block = blocks.shape
        total_rows = prod(prefix_shape) * group_size

        blocks = blocks.reshape(total_rows, bytes_per_block)
        scales = scales.reshape(total_rows, 1)

        # Process multiple rows per block for better GPU utilization
        rows_per_block = 8
        num_blocks = (total_rows + rows_per_block - 1) // rows_per_block

        @T.prim_func(private=True)
        def dequant_kernel(
            blocks_handle: T.handle,
            scales_handle: T.handle,
            lut_handle: T.handle,
            out_handle: T.handle,
        ):
            T.func_attr({"tir.noalias": True, "tir.is_scheduled": 1})
            blocks_buf = T.match_buffer(blocks_handle, (total_rows, bytes_per_block), "uint8")
            scales_buf = T.match_buffer(scales_handle, (total_rows, 1), "int32")
            lut_buf = T.match_buffer(lut_handle, (16,), out_dtype)
            out_buf = T.match_buffer(out_handle, (total_rows, 2 * bytes_per_block), out_dtype)

            # Shared memory for LUT (16 values) and cached exp2 scales (per row)
            lut_shared = T.alloc_buffer((16,), out_dtype, scope="shared")
            scale_shared = T.alloc_buffer((rows_per_block,), "float32", scope="shared")

            with T.block("init_dequantize"):
                for block_idx in T.thread_binding(num_blocks, thread="blockIdx.x"):
                    for local_idx in T.thread_binding(rows_per_block * bytes_per_block, thread="threadIdx.x"):
                        # Load LUT into shared memory (first 16 threads)
                        with T.block("load_lut"):
                            vblock, vlocal = T.axis.remap("SS", [block_idx, local_idx])
                            if vlocal < 16:
                                lut_shared[vlocal] = lut_buf[vlocal]

                        # Load and compute exp2 scales into shared memory (one per row)
                        with T.block("load_scales"):
                            vblock, vlocal = T.axis.remap("SS", [block_idx, local_idx])
                            local_row = vlocal // bytes_per_block
                            is_first_in_row = (vlocal % bytes_per_block) == 0
                            vi = vblock * rows_per_block + local_row
                            if is_first_in_row and vi < total_rows:
                                exp_val = scales_buf[vi, 0]
                                scale_shared[local_row] = T.exp2(T.cast(exp_val, "float32"))

                        # Sync threads to ensure shared memory is populated
                        with T.block("sync"):
                            T.evaluate(0)

                        # Main dequantization using shared memory
                        with T.block("run_dequantize"):
                            vblock, vlocal = T.axis.remap("SS", [block_idx, local_idx])
                            local_row = vlocal // bytes_per_block
                            vj = vlocal % bytes_per_block
                            vi = vblock * rows_per_block + local_row

                            if vi < total_rows:
                                block_val = blocks_buf[vi, vj]
                                ldexp_scale = scale_shared[local_row]

                                idx_low = T.cast(block_val & T.uint8(0x0F), "int64")
                                idx_high = T.cast(block_val >> T.uint8(4), "int64")

                                # Dequantize using shared memory
                                out_buf[vi, 2 * vj] = lut_shared[idx_low] * ldexp_scale
                                out_buf[vi, 2 * vj + 1] = lut_shared[idx_high] * ldexp_scale

        out = nn.tensor_ir_op(
            dequant_kernel,
            "dequant_mxfp4",
            args=[blocks, scales, lut],
            out=nn.Tensor.placeholder((total_rows, 2 * bytes_per_block), dtype=out_dtype),
        )

        return out.reshape(*prefix_shape, 2 * group_size * bytes_per_block)
```

</details>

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

With this, weights remain in MXFP4 format in global memory and are dequantized on-the-fly during computation, eliminating intermediate BF16 tensors and reducing global memory bandwidth.


#### Comparison

| Case | Implementation | Memory State | Performance |
|-------|----------------|--------------|-------------|
| PyTorch original | `_get_mxfp4_tensor` | Dequantized to BF16 at load time → stored in memory | No memory savings from quantization |
| TIR Dequantize | `__dequantize_mxfp4_weight` | Separate TIR op → writes to global memory | Faster than Python, still have overhead |
| Fused Einsum | `run_einsum` with on-the-fly dequant | Quantized in memory, dequantized on-the-fly during computation; no intermediate BF16 materialization | Memory efficient + faster |
