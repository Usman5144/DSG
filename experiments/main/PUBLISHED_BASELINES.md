# Published baselines and prior art

This document defines actual comparison algorithms, not a wish list or a declaration that DSG wins. The external model-dependent comparisons are implemented but not yet executed here.

| Paper / venue | Implemented comparator | Fidelity and relevance |
|---|---|---|
| Thorne et al., FEVER (NAACL 2018) | Any complete annotated evidence set; oracle on extractive variants, NLI-thresholded on natural briefs (`fever_complete`) | Existing evidence-completeness component, not the entire FEVER leaderboard task (which also requires predicted correct label and retrieved evidence). Boolean DSG is equivalent at hard inputs. Strong and indispensable prior structural baseline. |
| Wadden et al., SciFact (EMNLP 2020) | Released expert rationale sets and claim labels | Existing complete rationale supervision; not claiming novelty for alternative rationales or comparing our score with the original retrieval leaderboard. |
| Kim, Lee and Lee, Telling Incomplete Truths (EMNLP 2026), §3.3 | Mean NLI entailment over reference inventory (`cfr`) and `all_entail` at .5, using their named NLI checkpoint `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | Faithful CFR and all-entail aggregation and judge; adapt their critical-sentence inventory to our union of minimal released sets, reader task differs. Their reader-only design also precedes ours. Not a reproduction of all 47 generators or their criticality ablation. |
| Lin, ROUGE (2004) | ROUGE-L recall and F1 with `rouge-score==0.1.2`, stemmer, reference union text | Standard published lexical metric via Google Research implementation; different task and reference, no cross-paper score comparisons. |
| Zhang et al., BERTScore (ICLR 2020) | `bert-score==0.3.13`, RoBERTa-base layer 9, no IDF/rescaling, recall and F1 | Authors' implementation, declared configuration, union reference. Not the authors' highest-cost checkpoint or default across all tasks. |
| Laban et al., SummaC (TACL 2022) | SummaC-ZS formula with official VitaminC/MNLI model `tals/albert-xlarge-vitaminc-mnli`: mean across response sentences of max source-sentence entailment minus max source-sentence contradiction | Reimplementation of published zero-shot max/mean formula and checkpoint, not official Conv or its original summarization benchmark. Source sentences use dataset boundaries and response uses deterministic sentence/newline splitting, so not a bitwise reproduction. |
| Min et al., FActScore (EMNLP 2023) | Source-to-response sentence NLI precision | Factual-precision adaptation only: fixed local context and sentence segmentation, not published atomic extraction/retrieval pipeline. Do NOT label it FActScore or claim outperforming official FActScore. |
| Dejl et al., Comprehensiveness Metrics (ACL Findings 2026) | `e2e_fixed_unit_coverage` (local direct yes/no coverage of each provided reference unit, count fraction) and `direct_sufficiency` | Adaptation of direct coverage scoring with a frozen FLAN-T5-base judge and known reference units, not original free-form atom extraction or full QA/NLI graph pipeline. Must not present as exact reproduction of their method. |
| Strong non-published controls | Length, hard recall, min/max probability, all-unit product, max route mean/min/product, naive route union, learned flat/route-product/naive-union predictors | Essential to test whether learned/simple alternatives already explain any improvement. Calibration and comparator selection confined to project dev. |
| DSG candidate | Exact independent-marginal DNF probability, standalone and augmentation of the same learned model | Candidate empirical metric; not novel Boolean logic or novel probability theory. |

## Source records

- FEVER official dataset / evidence definition: https://fever.ai/dataset/fever.html ; https://fever.ai/2018/task.html
- SciFact data schema and released source: https://github.com/allenai/scifact/blob/master/doc/data.md ; https://github.com/allenai/scifact
- Kim et al., original methods §3.3 and appendix model checkpoint: https://aclanthology.org/2026.emnlp-main.656/ ; https://aclanthology.org/2026.emnlp-main.656.pdf
- ROUGE: https://aclanthology.org/W04-1013/ ; https://github.com/google-research/google-research/tree/master/rouge
- BERTScore: https://arxiv.org/abs/1904.09675 ; https://github.com/Tiiiger/bert_score
- SummaC: https://aclanthology.org/2022.tacl-1.10/ ; https://github.com/tingofurro/summac/blob/master/summac/model_summac.py
- FActScore: https://aclanthology.org/2023.emnlp-main.741/ ; https://github.com/shmsw25/factscore
- Dejl et al.: https://aclanthology.org/2026.findings-acl.1744/ ; https://aclanthology.org/2026.findings-acl.1744.pdf
- Further relevant work: Atomic Self-Consistency https://aclanthology.org/2024.emnlp-main.706/ ; EviReport https://aclanthology.org/2026.findings-acl.1397/ ; Recall Is Not Completeness https://aclanthology.org/2026.nllp-1.22/ ; ConditionalQA https://aclanthology.org/2022.acl-long.253/ ; ShARC https://sharc-data.github.io/ . ConditionalQA/ShARC are not in this release because a condition list is not sufficient evidence that multiple independently sufficient routes were explicitly annotated. No claim of full literature coverage.

Published SOTA scores are not imported and compared to a different dataset/task. Every comparator must score the same briefs and predict the same independent reader correctness outcomes. Where original method components are adapted, report the adaptation. Official published methods that were not implemented in full must not be listed as defeated. The study tests incremental prediction, not a ranking of generation systems.
