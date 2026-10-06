---
type: concept
tags: [概念]
---

# FlashAttention

**定义**：一种 IO 感知的精确注意力计算算法，通过分块（tiling）和重计算技术在不牺牲精度的前提下显著减少 GPU 高带宽内存（HBM）的读写量，大幅提升注意力层的训练和推理速度。

**相关论文**：[[2025-MoBA]], [[2024-LongAlign]]
