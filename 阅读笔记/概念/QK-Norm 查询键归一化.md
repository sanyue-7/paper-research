---
type: concept
tags: [概念]
---

# QK-Norm (Query-Key Normalization)

**定义**：在计算注意力分数之前，沿头维度对Query和Key向量进行归一化处理（通常使用LayerNorm或RMSNorm）。这一技术最初被引入以解决大规模模型训练中的数值不稳定性问题。

**影响**：虽然QK-Norm能稳定训练过程，但最新研究发现它可能损害LLM的长上下文建模能力。QK-Norm会改变注意力分布模式，影响模型对远距离token的关注。

**相关论文**：[[2025-RopeToNope]]
