# Proposal v2 rubric assessment and submission readiness

**Assessment date:** 2026-11-02  
**Basis:** current 20-page English Proposal PDF, editable source, 18 paper-body reading notes, and the course marking scheme. This is an internal estimate, not an instructor mark.

## Estimated score

| Criterion | Weight | Estimate | Reasoning |
|---|---:|---:|---|
| Problem Specification & Research Objectives | 20 | **15** | The task, scope, objectives, and falsifiable questions are clear and tied to sparse prefill. The significance is plausible, but the independent research increment is still conditional. |
| Literature Review & Background | 20 | **14** | Eighteen full paper texts have structured notes and are compared by method stage and intervention. The review names close neighbors and avoids an unsupported novelty claim. The covered set is not an exhaustive audit; several relevant items are preprints, and the remaining distinction is narrow. |
| Methodology & Technical Approach | 25 | **18** | The proposal specifies the model, data snapshot, full-input/complete-KV controls, question-token rows, legal token-pair cost, baselines, metrics, split, confound handling, and correctness/stop gates. The PDF adapter, kernel fidelity, and target-hardware run are unverified. |
| Project Planning & Feasibility | 15 | **10** | A phased schedule, Gantt-style table, dependencies, risks, and mitigations are present. Feasibility is conditional because no target 4090 is available in this round and data/model/rendering checks remain future work. |
| Report Quality & Presentation | 20 | **16** | The report is coherent, consistently cited, and exactly 20 pages including cover and references. Personal cover fields remain placeholders, and final course language/AI-disclosure/submission rules have not been confirmed. |
| **Total** | **100** | **73/100** | **Very Good band (70–84)** under the course rubric; rough uncertainty range **69–77**. |

## Why the previous 69/100 changed

The earlier 69/100 was a provisional score made before all 18 cited paper bodies had been read and compared. It was not based on having no papers at all: the repository already contained paper metadata, some existing notes, and a partial structured reading set. The weakness was that the literature synthesis and the report's research-gap wording had not yet been checked against every cited full text. The current estimate rises modestly because the argument, controls, and presentation are now more complete. The full-text review also exposed closer overlaps, so it does **not** justify a large Literature Review or novelty-score increase.

The estimate remains below the upper bands mainly because the rubric awards marks for originality and feasibility, while neither the independent method gain nor the implementation and hardware feasibility has been demonstrated. A proposal is allowed to test an open hypothesis; it should not claim those results in advance.

## Submission readiness

**Can serve as a Proposal submission basis:** yes.  
**Ready to submit unchanged:** no.

Before submission, fill the author name and student ID, confirm the lecturer/supervisor field, verify the latest language and AI-use instructions, and follow the actual submission portal/file naming requirements. The report has no page-count margin: any added required declaration must fit within 20 pages or the course's confirmed counting rule must permit it. The candidate topic and method remain provisional, and no experiment or hardware feasibility result is claimed.

## Format rules still to confirm

The Marking Scheme requires five content areas and a maximum of 20 pages, and asks for a clear plan including a Gantt chart or equivalent, consistent citations, and professional presentation. The reviewed course documents do not establish a specific language, mandatory template, font/margin/line-spacing settings, exact title-page/signature format, required citation style, page-count treatment of cover/references/appendices, AI-use declaration wording, or portal/file-name specification. The current report conservatively counts every page, including cover and references.

The document names, page counts, search expressions, and result of the format-rule check are recorded in [`08_format_rule_search_log.md`](08_format_rule_search_log.md). Recheck the latest course portal or announcement before submission because local copies may not include newer instructions.
