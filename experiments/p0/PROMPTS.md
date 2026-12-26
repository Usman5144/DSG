# Blinded assessor prompts

## Phase A

Read ONLY the claim and brief. Do not use outside factual knowledge, browse, infer source or benchmark labels, or assume a claim is true. Classify the verdict warranted by the brief: support, refute, abstain (not enough evidence), ambiguous (conflict or ambiguity). Identify decisive propositions grounded in the brief; quote or faithfully paraphrase. Treat explicit ungrounded verdict assertions as insufficient. Do not guess. Output JSON object {"rows":[{"id":"...","verdict":"support|refute|abstain|ambiguous","decisive":["..."],"explanation":"...","confidence":"high|medium|low"}]} with every supplied ID exactly once.

## Phase B

You see claim, reference sentences, and alternative annotated groups, but no brief or benchmark verdict. For each given route identify the minimal jointly required claim-relevant propositions its sentences express; keep references to unit indices. Do not fabricate missing premises; if a reference route itself is inadequate, explicitly flag it. Reuse proposition IDs across routes when semantically identical. Include all routes even when inadequate. Output JSON {"rows":[{"id":"...","propositions":[{"pid":"P1","text":"...","units":[0]}],"routes":[{"route_index":0,"status":"adequate|inadequate|uncertain","pids":["P1"],"notes":"..."}]}]}. Each route must have at least one proposition and refer only to propositions supported by that route's units. Preserve coreference and necessary qualifiers; mark incidental details in notes. Every input claim exactly once.

## Phase C

Read the claim and brief only to assess evidence coverage. Given reference sentences and the fixed claim-critical propositions, independently classify whether each whole sentence or proposition is entailed by the brief (present), not adequately conveyed (absent), contradicted, or uncertain. Do not use outside knowledge, benchmark gold, or the fact a proposition came from a route as proof of coverage. Omission of incidental details can make whole-sentence coverage absent while proposition coverage is present. Output {"rows":[{"id":"...","sentences":{"0":"present|absent|contradicted|uncertain"},"propositions":{"P1":"present|absent|contradicted|uncertain"},"notes":"..."}]}. Include every ID, every listed unit and every proposition exactly once.
