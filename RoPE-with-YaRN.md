# RoPE with YaRN
## What is YaRN?
**YaRN**(Yet another RoPE extensioN method) is a method to extend the context window of RoPE-based models beyond their original training length with minimal fine-tuning, and is adopted by recent models such as _**gpt-oss**_.

RoPE encodes positional information using rotation matrices. When input sequences exceed the trained length, rotation angles go out of the learned range, causing performance degradation.

Several interpolation techniques have been proposed to compensate for this, but they still have limitations. YaRN attempts to complement for these.

#### Limitations of prior approaches
- **Position Interpolation (PI)**: Compresses positions to fit within the trained range. However, this also compresses low-frequency components, blurring the distinction between nearby tokens.
- **NTK-aware Interpolation**: Applies less compression to high frequencies and more to low frequencies. Better than PI, but still suboptimal.

#### YaRN's approach
1. **Frequency-dependent interpolation**: Leaves high frequencies (for nearby token distinction) mostly untouched, applies interpolation only to low frequencies (for distant token relationships)
2. **Attention scaling**: Corrects the shift in attention logit distribution caused by longer sequences
3. **Minimal fine-tuning**: Extends context with <0.1% of original pre-training data)

Reference: [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071) (Peng et al., 2023)

## Limitations in Existing TVM Implementations

The previous TVM implementation of YaRN had room for alignment with the reference PyTorch implementation:

### Ramp function boundary precision
- `yarn_find_correction_range()` used `floor`/`ceil` operations not present in the original YaRN paper
- This introduced quantization in the frequency interpolation ramp mask

### Frequency scaling approach
- The scaling factor was applied inside the exponent calculation
- This resulted in dimension-dependent scaling rather than uniform linear scaling
- Threshold calculation used the current dimension index `d` instead of `d_range`

## Our Improvements

### Ramp function fix
- Removed `floor`/`ceil` operations from `yarn_find_correction_range()`
- Now uses floating-point thresholds for accurate ramp mask computation

### Frequency scaling fix
- Changed from: scaling factor affecting the exponent
- Changed to: `freq = 1 / (scaling_factor * power(theta, exponent))`
- Scaling factor is now applied linearly, ensuring uniform scaling across all dimensions

### Dimension range fix
- Threshold calculation now uses `d_range` instead of `d`

These changes eliminate numerical discrepancies with the gpt-oss reference implementation.

Reference: [apache/tvm#18576](https://github.com/apache/tvm/pull/18576)
