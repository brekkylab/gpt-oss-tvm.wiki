### Getting Started
* [[Home]]
* [[Setup & Installation]]

### 0. Design Philosophy
* [[Project Goals|Design-Philosophy]]
* [[TVM Integration|TVM-Integration]]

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
    * YaRN RoPE Design
    * Limitations in Existing TVM Implementations
    * Our Improvements

### 2. Low-Level Optimization
* [[Custom Data Types|Custom-Data-Types]]
    * mxfp4 Implementation via TIR
