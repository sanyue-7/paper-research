# MM-ShiftKV: Decode-Aware Prefill-Stage KV Selection for Multimodal Large Language Models

## 文献信息与解析边界

- 作者：Jinsong Shu、Chenyang Wu、Zhongle Xie、Baokun Wang、Lidan Shou。
- 发表：Findings of ACL 2026；正文印刷页码 28964–28982。元数据依据 [项目文献索引](../../../../../Paper/Paper文献库板块索引_2026-09-08.md)，DOI 10.18653/v1/2026.findings-acl.1447。
- 原文：[ACL Anthology 官方 PDF](../PDFs/Shu_2026_MM-ShiftKV.pdf)；来源、页数与 SHA-256 见 [下载清单](../download-manifest.json)。
- 本文档覆盖正文第 1–8 节、方法附录 A、敏感度分析 D、额外实验 E 和基准说明 F；Figure 2、主要结果表、延迟/显存图和关键消融表已对照 PDF 检查。本文为中文结构化解析，不是逐句翻译或全文复制。

## 一句话说明

MM-ShiftKV 在多模态输入 prefill 完成后压缩 prompt KV cache，目标是让被保留的 KV 更符合之后 decode queries 的访问分布。它用 prefill hidden states 的均值/方差生成方差放大的 synthetic query proxies，以 proxy 对 prompt keys 的累计 attention mass 做分组投票，再按 per-head token budget 保留 KV。它是多模态文档理解与 prefill-only cache selection 的直接近邻，但优化的是后续 decode 的 KV 读取/存储，不是 prefill 内部 QK 连接图的稀疏计算。

## 章节导航

| 章节 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–2 | Prefill–decode query 分布差异及研究动机 |
| 2 Observation | 2–3 | hidden-state variance 差异和 coverage 波动 |
| 3 Method | 3–5 | query proxies、mass voting、预算 KV 选择 |
| 4 Experiments | 5–8 | 模型、DocVQA/OCR 等基准、质量和效率 |
| 5 Related Work、6 Conclusion、8 Limitations | 8–9 | 近邻、总结、作者明确限制 |
| Appendices A、D–G | 12–19 | 统计假设、参数敏感度、附加效率/数据分析 |

## 正文内容解析

### 摘要与引言：prefill queries 不一定代表后续 decode（PDF pp. 1–2；印刷 pp. 28964–28965）

多模态模型将图像/视频编码成大量视觉 token；生成文本答案时，decode 需反复读取 prompt KV。已有 prefill-only KV compression 通常用 prompt 期间得到的 attention 或 activation 估计 token 重要性，再将 prompt KV 缓存压缩一次并固定用于后续生成。这隐含假设：prefill 阶段的 query 表征大致代表 decode 阶段后续 query。

作者比较 OCRBench 上 Qwen2.5-VL-7B-Instruct 的 prefill 与 decode hidden-state 统计，报告 decode hidden states 的标准差在多个层明显更大。按真实 decode queries 计算，被压缩 cache 覆盖的 attention probability mass 在严格 budget 下也会下降并且波动。MM-ShiftKV 因而不声称在生成时动态重排 KV；它在 prefill 末端根据生成阶段可能出现的 query 行为生成代理 query，之后 decode 阶段使用固定 KV 子集。

### 2. 观察：方差低估会改变 KV 排名（PDF pp. 2–3；印刷 pp. 28965–28966；Fig. 1）

作者的机制假设是：prefill 阶段样本的 query scale 偏小，直接以这些 query 估计未来 KV 重要性会使某些语义关键的视觉 token 得分偏低。Figure 1 报告层级 mean 与 standard deviation，并比较不同 cache-selection 方法对 decode-stage attention mass 的覆盖。本文把“alignment”用于 prefill 生成的 KV cache 与 decode query distribution 相匹配，不是监督模型输出与事实证据页的 alignment，也不是训练式模型对齐。

### 3. 方法：方差扩展 proxy、分组覆盖投票与 token budget（PDF pp. 3–5；印刷 pp. 28966–28968；Eqs. 4–11、Fig. 2）

**统计量和 proxy query。** 对当前输入每一层的 prefill hidden states，按 feature 维计算样本均值 `μ_pre` 和标准差 `σ_pre`。逐层生成 `N` 个 Gaussian hidden-state proxies，其均值沿用当前样本 prefill mean，标准差乘方差扩展因子 `γ>1`。再用模型的 query projection 将它们映射为 query proxies，并赋予合成 future positions / RoPE 编码，以模拟之后会在 prompt 之前已存在 KV 上发起的查询。

**Proxy attention 与 group voting。** 每个 proxy 对 prompt keys 计算 attention distribution。将 `N` 个 proxies 划分为 `G` 组；每组对各 key 的 attention mass 求和，按质量从高到低排序，取累计 mass 达到阈值 `τ` 的最小 key 集。该组所选 key 各得一票，最终 vote count 越高表示在不同 proxy 子分布下越稳定地被关注。

**KV 预算。** 逐 layer、KV head 独立排名。为了生成稳定，强制保留最近一个 token；其余预算取 vote score 最高的 `C−1` 个 key。最后真实 prefill query 的 attention score 只作并列 vote 的 tie-breaker：`score = vote + λ·last-query attention`，默认 `λ=1`。这不是对所有 query-key QK 连接做稀疏 mask；它最终保存的是各层 KV cache 中的 token 子集。

**额外开销。** 每层、每 KV head 要对 `N` 个 proxy 与 `|T|` prompt keys 计算 attention 并聚合。作者给出时间复杂度 `O(N|T|)`；使用 streaming 实现时，额外峰值内存可限制在 `O(|T|)`。这部分发生在 prefill，换来后续 decode 使用较小且固定的 KV cache。

### 4. 实验设置（PDF pp. 5–8；印刷 pp. 28968–28971；Tables 1–4、Fig. 3）

**模型。** Qwen2.5-VL-7B-Instruct 与 LLaVA-v1.6-Vicuna-7B。实验在 NVIDIA H100 80GB、CUDA 12.8、FlashAttention 2.4.1 上运行，混合 fp16/bf16；greedy decoding，最多生成 64 tokens。报告结果平均三个随机种子。

**数据与指标。** DocVQA（ANLS）、OCRBench（exact match）、ChartQA、TextVQA、TextCaps（CIDEr）、MMMU（accuracy）。这些任务含单张文档/场景图像的 OCR、文档问答、图表理解、caption 与多模态推理。Qwen2.5-VL 平均输入长度中，DocVQA 约 4,830 tokens、OCRBench 1,245；此处的 benchmark 输入长度不能等同于多页 PDF 长上下文。

**Budget/超参数。** 每 KV head 的 token budget `C∈{64,128,256,512}`，除另行说明外统一应用于所有 layer/head；同一预算下比较 FullKV、StreamingLLM、ExpectedAttn、SnapKV、KEYDIFF 等。默认 `N=512`、`G=32`（每组 16 proxies）、`γ=10`、`τ=0.95`、`λ=1`；作者称这些值全局固定并在模型、数据集、预算间共享。

### 5. 质量与效率结果（PDF pp. 5–8；印刷 pp. 28968–28971）

**多模态任务质量。** Table 1 的 Qwen2.5-VL 平均分，budget 64/128/256/512 分别为 69.3/73.5/75.0/75.5；FullKV 为 75.4。budget 64 下，MM-ShiftKV 在 DocVQA 81.6、OCRBench 68.8、TextVQA 80.0，平均 69.3；对应强 prefill-only baseline SnapKV 平均 59.8、ExpectedAttn 57.8、KEYDIFF 55.2。budget 增大时，大多数结果靠近 FullKV。Table 2 的 LLaVA-v1.6 在 budget 64 下 MM-ShiftKV 平均 51.8，budget 512 时 58.3，FullKV 为 58.2。作者还把 MM-ShiftKV 叠加在 PyramidKV、AdaKV、SparseMM 预算策略上：不改原 token budget，严格预算下获得额外质量增益；增益随 budget 放宽而缩小。

以上均分需结合分项读：MMMU 等项目在非常低预算时未必有改善，且接近 FullKV 的总体均分不表示每个任务/预算都无损。论文主张的优势集中在 OCR、文档理解等受严格 KV budget 约束的场景。

**组件消融。** Qwen2.5-VL、budget 64 下，从 last-prefill-query baseline 出发，逐项加入 query proxy sampling、variance expansion、group voting，OCRBench 从 52.3 升到 54.5、59.6、68.3，TextCaps CIDEr 从 40.8 升到 45.5、48.6、50.4。敏感度分析报告 `γ=1`（不扩展方差）弱于 `γ=10`；`τ=0.95` 比 0.90/0.99 的质量—压缩折衷更稳；N 从128增至512改善结果，更多 proxies 的额外收益有限。样本级 mean centering 优于不 centering 或全局 mean；`λ=1` 让 last-query 仅作 tie-breaker。

**Decode latency 与显存。** Figure 3 的 32K 输入、每 head budget 256 配置报告 MM-ShiftKV decode latency 随输入长度增长近似平稳；32K 时相较 FullKV 最高约 1.9× per-token decode speedup。附录 Table 9 以 LLaVA-v1.6-7B、32K 输入给出端到端数据：FullKV TTFT 1.662s、总时间 29.26s、peak VRAM 32.87GB；MM-ShiftKV 为 2.042s、16.98s、18.62GB。prefill proxy 开销提高 TTFT 约 0.38s，但作者称相较总时间为约2.2%；总延迟比 FullKV 低约42%，峰值显存低约43%。SnapKV 在该表中的总时间为16.58s，略低于 MM-ShiftKV；准确率和延迟要结合比较，不能表述为它在所有指标上最快。

### 6–8. 相关工作、作者结论与限制（PDF pp. 8–10；印刷 pp. 28971–28973）

作者将 prefill-only KV compression 与 decode-time KV eviction 区分，并把 MM-ShiftKV 定位为一次性、decode-aware 的多模态 prompt KV selection。结论强调 prefill–decode 分布差异、variance-expanded query proxies 和 grouped voting 对受限 KV budget 的作用。

作者明确列出三项限制：第一，proxy sampling/voting 增加 prefill 计算，虽相对总推理时间较小仍可继续优化；第二，仅在 prefill 阶段做 cache selection，长上下文推理类任务可能需要 decode 时动态处理；第三，主要实验为图像和视频任务，换到其他模态/任务需要更多验证。

### 附录要点（PDF pp. 12–19；印刷 pp. 28975–28982）

- 附录 A 以 Gaussian-like hidden-state 统计和方差扩展作近似解释。作者保留 sample-wise prefill mean、扩大 sampling variance，而不直接把 proxy mean 对齐到 decode 的均值统计；这是本文设计选择，不是从实际 decode tokens 直接学习 query。
- 附录 D 的敏感度结果支持默认值 `γ=10`、`τ=0.95`、`N=512`，但主要敏感度数据用 Qwen2.5-VL、budget64 得到；不能视为每个模型/任务的最优参数。
- 附录 E 比较 global 与 layer-wise variance expansion：统一 γ 在所测设置稍优；同时比较 sample-wise mean、anchor 权重、模态统一处理与分开处理。作者报告统一处理文本和视觉的统计量优于模态分开 proxy。
- 附录 F 给出 baselines 与数据集说明；附录 G 提供定性 case study。数据集中的 DocVQA 是文档图像问答 benchmark，不是长 PDF 多页检索/跨页推理 benchmark。

## 对当前候选题目的含义

1. **是多模态文档 QA 的强近邻，但任务和预算对象不同。** MM-ShiftKV 使用 Qwen2.5-VL，测 DocVQA/OCRBench，并在 prefill 末端做 KV token selection；候选若研究 Qwen2.5-VL PDF 输入，必须把本方法纳入文献和 baseline 比较。MM-ShiftKV 主要预算每 KV head 保留多少 token；候选可区分在 prefill attention 计算阶段预算 QK 连接/页面间 block，而不是保留的 KV 数。
2. **“问题—证据页对齐”可作为概念，但需要与 proxy-vote 问题分开。** 本文对齐 prefill cache 与未来 decode query distribution，没有以 gold 支持页或证据完整度监督选择。若候选要叫“query–evidence alignment”，需定义 page-level evidence label、page hit/coverage、答案正确性或因果对照，并证明相较现有 token-wise attention mass/vote 有新机制信息。
3. **“长上下文”的证据范围不同。** 论文 DocVQA 在 Qwen 模型上的平均输入约4.8K tokens；虽然还测 32K 显存/延迟曲线，长输入效率不等同多页文档 QA。应另用真正多页长文档基准验证页码映射、跨页证据和输入长度。
4. **方法不是稀疏 attention prefill。** 它仍然先对整个输入执行标准 prefill，再压缩 cache；论文关心生成阶段 cache memory/read 和 latency。不能把 1.9× decode speedup 当作 prefill attention sparse-kernel 加速。
5. **复现边界。** 论文在 H100 80GB、特定模型框架中测得结果，并多次使用 Gaussian proxy sampling；当前机器和 Qwen PDF processor、随机 proxy 性能波动需独立核验。

## 本文已确认与尚未确认

- 已从正文/附录核对方法公式、默认 hyperparameters、Qwen/LLaVA 两模型、数据集、KV budgets、主表、质量/显存/延迟和作者限制；Figure 2、Table 1、延迟表及主要方法页已视觉复核。
- 尚未在项目环境复现 proxy sampling 与 cache-selection APIs；未测真实多页 PDF、跨页支持证据定位或当前可用 GPU。
- 文中引文未逐条复核；引用元数据仍以项目权威索引为准。
