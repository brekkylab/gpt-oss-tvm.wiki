# Welcome to gpt-oss-tvm

**gpt-oss-tvm** is a project aimed at porting and compiling OpenAI's [_**gpt-oss**_](https://github.com/openai/gpt-oss) architecture using **Apache TVM**, a state-of-the-art compiler framework for deep learning.

The primary goal of this project is to achieve a **TVM-based implementation that matches the PyTorch reference implementation with minimal numerical error**, while exploring the engineering challenges and opportunities that arise when integrating modern LLM architectures into a compiler-based framework. While we adhere to the original network structure, naming conventions, and operation units of _**gpt-oss**_, we have adapted the execution flow to align better with **TVM**'s compilation and runtime model.

> **Note:** While some operation speed optimizations are applied, the main contribution of this project is the structural integration of the architecture of _**gpt-oss**_ into the **TVM** ecosystem, rather than raw performance tuning.

---

## Understanding _**gpt-oss**_

### What is _**gpt-oss**_?

_**gpt-oss**_ represents OpenAI's effort to provide an open-source, reference implementation of a modern large language model. Unlike many black-box commercial models, _**gpt-oss**_ is designed with **transparency and reproducibility** in mind, offering researchers and practitioners a clear blueprint for training and deploying state-of-the-art generative models.

#### Key Architectural Characteristics

*   **Mixture-of-Experts (MoE) Scaling:** Instead of densely scaling model width uniformly, _**gpt-oss**_ employs a **MoE architecture** that activates only a subset of expert modules per token. This allows massive parameter counts (20B, 120B) without proportional increases in compute.

*   **Sliding Window Attention (SWA):** Rather than computing attention over the entire sequence (O(n²) complexity), _**gpt-oss**_ uses a **per-layer controlled sliding window** approach where some layers use full attention and others use local (windowed) attention. This dramatically reduces memory and compute requirements while maintaining model capacity.

*   **Advanced Positional Encoding (YaRN RoPE):** _**gpt-oss**_ employs **YaRN (Yet another RoPE for Non-trivial context)**, an advanced variant of Rotary Position Embeddings that improves performance on longer sequences through dynamic interpolation of embedding dimensions.

*   **Efficiency-First Design:** Every component—from tokenization to the final logit computation—is architected for production-scale efficiency. This includes pre-trained sink parameters (attention registers) for superior attention calibration and load-balanced routing strategies to maximize Mixture-of-Experts (MoE) throughput.

---

## Understanding Apache TVM

### What is TVM?

**Apache TVM** is an open-source compiler framework that automatically optimizes deep learning workloads across diverse hardware targets. Instead of manually writing GPU kernels or relying on monolithic frameworks like PyTorch, **TVM** abstracts the compilation pipeline into several layers:

1.  **Frontend:** Imports models from PyTorch, ONNX, TensorFlow, etc.
2.  **High-Level IR (Relax):** Framework-agnostic intermediate representation for neural networks.
3.  **Low-Level IR (TIR):** Loop-based tensor computation representation with explicit control over schedules and memory layouts.
4.  **Backend Code Generation:** Generates optimized machine code (CUDA, CPU, Vulkan, Metal, etc.) for the target hardware.
5.  **Runtime:** A lightweight inference engine with minimal dependencies.

### TVM's Strengths and Constraints

#### Strengths
*   **Multi-target Compilation:** Write once, deploy everywhere.
*   **Automated Optimization:** Features like AutoTVM and AutoScheduler use machine learning to find optimal schedules.
*   **Fine-grained Control:** For advanced use cases, TIR allows hand-crafting kernels with explicit memory and thread management.
*   **Active Research Community:** Continuous improvements and new operator support.

#### Constraints
*   **Incomplete Operator Coverage:** Some specialized operations (like pre-trained sink token attention) lack native support.
*   **Compilation Overhead:** Models must be compiled before inference; the first-run compilation can be slow.
*   **Learning Curve:** Understanding **TVM**'s multi-layer abstraction requires deeper systems knowledge compared to high-level frameworks.

---

## Why _**gpt-oss**_ + **TVM**?

### The Integration Challenge

Bringing _**gpt-oss**_ into the **TVM** ecosystem is non-trivial. The model was designed and trained in PyTorch, where every architecture detail—from MoE routing to sink token handling—is supported out of the box. **TVM**, being a compiler-first framework, has a different operational philosophy:

*   **PyTorch:** "Define computation dynamically, let the framework figure out execution."
*   **TVM:** "Explicitly declare computation, let the compiler optimize it for your hardware."

This mismatch creates engineering challenges:

1.  **Operator Mismatch:** Some operations don't map directly to existing **TVM** operators.
2.  **Memory Model Divergence:** PyTorch's dynamic memory allocation differs from **TVM**'s static, pre-allocated memory plans.
3.  **Numerical Precision:** Translating model weights and intermediate computations across frameworks while maintaining numerical consistency requires careful attention.

### Why Should We Compile _**gpt-oss**_?

While PyTorch provides excellent flexibility for research and training, **compiled inference** offers significant advantages for deployment:

1.  **Performance Portability:** A **TVM**-compiled model can run efficiently across diverse hardware: NVIDIA GPUs, AMD GPUs, Apple Silicon (Metal), Vulkan-enabled devices, and even CPUs.
2.  **Memory Efficiency:** **TVM**'s compiler optimizations—operator fusion, memory layout optimization, and kernel scheduling—can reduce memory footprint and bandwidth consumption.
3.  **Production Readiness:** Compiled models are smaller (no framework overhead), faster (optimized kernels), and more suitable for edge and resource-constrained deployments.
4.  **Research Bridge:** Understanding how modern architectures map to lower-level compiler representations illuminates both the model design and the compiler infrastructure.

### Strategic Value

Despite these challenges, porting _**gpt-oss**_ to **TVM** is valuable for several reasons:

1.  **Validating Compiler Maturity:** Successfully compiling a modern, complex architecture (MoE + SWA + advanced positional encoding) demonstrates **TVM**'s readiness for production LLM inference.

2.  **Pushing Compiler Boundaries:** The project identifies gaps in **TVM**'s operator library and develops solutions, directly contributing to the ecosystem.

3.  **Enabling Edge Deployment:** A compiled _**gpt-oss**_ model can run on diverse hardware—from datacenter GPUs to consumer devices—without framework dependencies.

4.  **Educational Value:** The project provides a detailed case study of how modern LLM architectures interact with low-level compiler abstractions.

---

## Project Scope & Contributions

### Primary Goal: Correctness with Minimal Error

We prioritize **numerical error with the [PyTorch reference implementation](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py)**. While performance optimizations are applied where applicable, the focus is on faithful translation of the architecture.

### Key Contributions

This project has developed several novel approaches to bridge the gap between _**gpt-oss**_'s design and **TVM**'s capabilities:

*   **Applying Attention Sink:** A mathematically equivalent workaround using LogSumExp (LSE) and Sigmoid to replace unsupported attention operations.
*   **Flexible Per-layer Sliding Window:** We expanded the scope of sliding window attention (SWA) to compute more 'correct' attention values for long user context, and made per-layer SWA applicable to _**gpt-oss**_.
*   **TIR-level MoE Implementation:** Direct TensorIR implementations of MoE Einsum and Gating for fine-grained optimization.
*   **YaRN RoPE Refinements:** Corrected and improved positional embedding logic aligned with the reference.
*   **Dequantization support for `mxfp4`:** TIR-based implementation and operator fusion of `mxfp4` dequantization for efficient low-precision computation.

---

## How to Navigate This Wiki

### For First-Time Readers
Start with the **Design Philosophy** section to understand how we've adapted _**gpt-oss**_ for **TVM**.

### For Implementers
Jump to **Architectural Implementations** to see detailed code and design decisions.

### For Performance Enthusiasts
The **Low-Level Optimization** section covers custom kernels, data types, and compiler-level tuning.

### For Contributors
Refer to the **Contribution Guide** to understand how to extend or improve the codebase.

---

## Quick Links

*   **[Setup & Installation](Setup-&-Installation)** — Get the environment running in minutes.
*   **[Design Philosophy](Design-Philosophy)** — Understanding our adaptation strategy.
*   **[Architectural Implementations](Attention-Mechanism)** — Deep dive into each component.

---

## Disclaimer & Status

This is an active research/engineering project. The codebase is under continuous refinement, and some features may still be in development. Please refer to the main repository README for the latest status and known limitations.
