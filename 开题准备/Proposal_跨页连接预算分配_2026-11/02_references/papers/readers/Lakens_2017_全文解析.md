---
date: 2026-11-06
skills: [nature-writing, nature-downloader]
---

# Equivalence Tests：正文阅读记录

## 来源与阅读范围

Daniël Lakens，2017，*Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses*，*Social Psychological and Personality Science*，8(4):355–362，DOI [10.1177/1948550617697177](https://doi.org/10.1177/1948550617697177)。Crossref主标题为Equivalence Tests、副标题与PDF合为完整题名；作者、卷期页与原文核对。书目以[权威索引](../../../../../Paper/Paper文献库板块索引_2026-09-08.md)为准。

[本地PDF](../PDFs/Lakens_2017_Equivalence_Tests.pdf)，[作者所在TU/e机构库版本](https://pure.tue.nl/ws/portalfiles/portal/80918653/lakeequi2017.pdf)，[PMC全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/)。共9物理页：p.1机构库封页，pp.2–9为期刊pp.355–362。已阅读全文、公式、图1、表1、注释及参考文献；不下载或运行附带表格/R包/SI。SHA-256 `c0401dc3f530894e40cb7fbd9ba2059c9d473892585b0c69c72b0f50d03cee16`。

## 全文论证

- **摘要和引言，物理pp.2–3：**不显著不能证明零效应；应针对事先定义的有意义效应边界判断实际等效。SESOI与“精确等于零”不同，边界有具体操作化范围。
- **Testing for Equivalence，pp.3–4：**TOST对下、上边界分别作单侧检验；两者都拒绝才能得等效结论。图1区分等效、非零、两者兼有、均无法确定。传统双单侧α=.05对应90%双侧区间；不能把所有95%区间包含判据都称作相同水平的TOST。
- **独立均值比较，p.4：**给出等方差和Welch形式，标准化/原量纲边界的转换与计算示例。示例来自心理学，不是本项目LLM分数的推荐阈值。
- **功效和依赖均值，p.5：**边界越窄所需样本越大；依赖比较须处理相关性。表1是特定检验和效应假设下的样本量，不适用于直接给PDF簇数定额。
- **单样本、相关和meta-analysis，p.6：**给出对应统计量与标准误处理。不能用其中独立/配对t检验公式代替本项目文档聚类重采样。
- **Setting Equivalence Bounds，pp.6–7：**讨论理论、实践、资源与功效的界限；边界应预先规定并报告。不能依据留出结果选择容易满足的等效带；资源限制也不使大的等效带自动具有任务意义。
- **Discussion、Notes及引用，pp.7–9：**等效结论受操作化、测量质量与研究设计约束；原量纲边界可避免标准差改变导致含义漂移。p.8 Note 2明确90%区间与两个5%单侧检验的关系。

## 对当前Proposal的使用边界

**引用支持：**§4.4预先定义等效带、区分不结论与实际等效、不能从不显著推出无效的解释原则。

**保留的本研究规则：**仍用95%文档聚类bootstrap区间整体落在预定带内的区间包含判据；不改成90%区间，也不声称实施了传统α=.05 TOST。该选择比对应90%区间更严格，但不能绕过bootstrap在有限文档下的覆盖问题。

δ与等效带仍在E1后、留出评分前冻结：用官方score原量纲说明实践含义，E1用于检查可辨识精度，不因功效不足就随意放宽意义标准。文章不直接确定本项目阈值、文档数、显著性程序或奖励有效性。

原始提取、Crossref字段及下载清单存于工作区 `02_references/`。本次只形成来源依据，未产生模型或统计实验结果。
