# TIR-based support for MXFP4

## MXFP4 Quantization
### What is MXFP4
MXFP4 (Microscaling FP4) is a 4-bit floating-point format where a group of elements shares a single scale factor. This reduces memory footprint while maintaining reasonable precision for inference.

For more details, see [OCP Microscaling Formats Specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mxfp4-mxfp6-mxfp8-mxint8-v1-0-2025-01-28-pdf).

### MXFP4 Implementation and Operator Fusion via TIR
Based on the gpt-oss implementation.   

**Initial approach:** Separate dequantization kernel that unpacks MXFP4 weights into full precision, then performs einsum on the dequantized tensor.

**Fused approach:** Dequantization logic is fused directly into the einsum loop. Instead of materializing the full dequantized weight tensor, each weight value is unpacked on-the-fly during accumulation:
```python
# Initial: dequantize → einsum (two passes, intermediate tensor)
# Fused: einsum with inline dequantization (single pass, no intermediate)

# Compute position within block
group_idx = in_idx // 32
byte_idx = (in_idx % 32) // 2
is_high = (in_idx % 32) % 2

# Extract nibble and dequantize inline
block_val = blocks[e_idx, out_idx, group_idx, byte_idx]
nibble_idx = (block_val >> (is_high * 4)) & 0x0F
dequantized = lut[nibble_idx] * exp2(scale - 127)

# Accumulate directly
sum += x[in_idx] * dequantized
```