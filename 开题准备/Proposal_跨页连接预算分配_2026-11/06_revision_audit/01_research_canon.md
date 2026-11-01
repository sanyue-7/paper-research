# Proposal v2 Research Canon

**核对日期：2026-11-02**  
**用途：** 本轮完整正文阅读与 Proposal v2 的事实/范围基线。研究论断仍以原论文 PDF、课程材料和固定数据快照为准。

## 已确认

- 学位研究上位方向为 **Long Context Alignment in LLMs / 长上下文能力拓展**；导师确认的具体技术主线是长文本 selective / sparse attention。
- 用户暂定将本项目中的“alignment”理解为：**稀疏注意力下，question/query tiles 与支持答案的 PDF 证据页/块之间的可用连接是否保留、如何分配**。此处不是偏好对齐、指令对齐或训练式 alignment。
- 当前计划的主模型是 `Qwen2.5-VL-7B-Instruct`；当前主数据为 MMLongBench-Doc 固定 commit `d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384`。
- 本轮完成 18 篇正文 PDF 的校验与逐篇结构化阅读；只下载正文，未下载 Supporting Information。
- 本轮**没有可用 RTX 4090**供核验。模型加载、多页 PDF adapter、稀疏 kernel correctness、峰值显存和实测运行时间均未知。
- 课程 Proposal 正文不超过 20 页；课程 Marking Scheme 明确及格线 50/100。按已核课程材料，没有发现提交前必须完成 GPU pilot 的要求；语言与 AI 使用披露规则尚需按最新正式通知确认。
- 课程截止日期为 2026-11-06 23:59（项目计划记录）。

## 暂定研究定位

18 篇全文显示，query-aware prefill、attention mass/coverage 自适应预算、多模态稀疏 kernel、问题—页面检索、PDF evidence block sampling 均有直接或紧密近邻。因此：

1. **不把**“query-aware sparse attention”“按页选择相关证据”或“coverage-aware budget”本身写成已证实创新。
2. 当前更可靠的 Proposal 主线是：在相同 Qwen2.5-VL、多页 PDF 全输入、完整 KV 与匹配的稀疏连接预算下，研究 gold evidence page span 与 sparse-vs-dense QA loss 的关系，并比较全局稀疏、均匀页配额和候选 query-conditioned 页组配额。
3. 页组预算规则是条件性实验臂。只有在正确性门槛通过且同分数、同总连接数下稳定优于 global/uniform/random/static/coverage-threshold 控制时，才能主张具体方法增量；否则主贡献降为边界评估。
4. 数据中的 gold page 只能用于分层、覆盖指标与离线诊断上界，不得输入可部署 selector。

## 暂定 v2 题目

- 中文：**稀疏预填中的查询—证据连接：长上下文多页 PDF 问答的同预算研究**
- English: **Query-to-Evidence Connectivity under Sparse Prefill for Long-Context Multi-Page PDF Question Answering: A Matched-Budget Study**
- 题目状态：**Proposal v2 暂定标题**。相较于笼统使用“alignment/对齐”，`connectivity/连接`更准确地描述本研究实际操控的 query-token 行与证据页 key tiles 的预填注意力连接；它把长上下文对齐方向操作化，同时不暗示偏好对齐、已建立的新算法或已验证的效果。不是最终 Dissertation 标题。

## 未知/未冻结

- Query-to-evidence page alignment 在当前具体研究增量上的最终边界：暂按已读 18 篇限定比较，非穷尽全领域撞车结论。
- VecAttention 到 Qwen2.5-VL-7B 的实际算子适配、页号到视觉 token span 的正确映射。
- 在目标环境的显存/时延、稀疏注意力是否有净效益、抽样预算与样本规模。
- 最终选题、是否保留候选页组算法臂、最终分数与最终提交模板/语言要求。

## 规范优先级

文献元数据按 `Paper/Paper文献库板块索引_2026-09-08.md`；逐篇技术细节回到 `02_references/papers/PDFs/` 对应 PDF 与同名 `readers/*_全文解析.md`；课程要求回到 `03_course_evidence/` 记录的正式 PDF；动态任务状态由 `PLANS.md` 维护。
