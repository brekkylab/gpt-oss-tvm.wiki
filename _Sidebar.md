### Getting Started
* [[Home]]
* [[Setup & Run]]

### 0. [[Design Philosophy]]

### 1. Architectural Implementations
* [[Attention & Sliding Window|Attention-Mechanism]]
    * TVM Native Attention Structure
    * Per-layer Sliding Window (SWA)
    * Sink Token Workaround (LSE + Sigmoid)
* [[Mixture-of-Experts (MoE)|MoE-Implementation]]
    * TIR-based MoE Einsum
    * Gating Network Implementation
    * Comparison with Standard TVM Approaches
* [[Positional Embeddings|YaRN-RoPE]]
    * YaRN Design
    * Limitations in Existing TVM Implementations
    * Our Improvements

### 2. Low-Level Optimization
* [[TIR-based support for MXFP4|TIR-mxfp4]]
    * What is MXFP4
    * MXFP4 Implementation and Operator Fusion via TIR
