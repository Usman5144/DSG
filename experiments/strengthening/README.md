# DSG strengthening v2 — continuation package

Completed now: recovered exact canonical archive (SHA-256 and all 18 recorded file hashes + CRC checked); executed same-claim concordance for all 23 frozen scores, both readers and 3 domain groupings; generated prediction similarity and reader agreement diagnostics; reviewed proposed published baselines and closest prior art; drafted main paper. No old experiments repeated, no neural scoring, no paid calls.

## Next single Mac step

Download/unzip this package to Downloads, then:

```bash
cd ~/ACL2027/DSG/DSG_FULL_STUDY
.venv/bin/python ~/Downloads/DSG_STRENGTHENING_V2/mac/export_dsg_inputs.py \
  --out ~/Downloads/DSG_RAW_INPUTS_10_GENERATORS.zip
```

Upload **DSG_RAW_INPUTS_10_GENERATORS.zip** here when PASS appears. The script validates the exact existing canonical zip, copies only hash-matching task, response and run-manifest JSON/JSONL files, tests the output and never accesses a database, re-runs analysis, downloads models, or sends requests. If previously successful, it verifies and reuses the output. No live queue copies. It is fixture-tested but cannot be executed on your Mac in this chat. The resulting archive is research data; review before uploading.

## Optional separate read-only Claude/Gemini investigation

Can be run independently, not a prerequisite to the main export:

```bash
cd ~/ACL2027/DSG/DSG_FULL_STUDY
.venv/bin/python ~/Downloads/DSG_STRENGTHENING_V2/mac/diagnose_background_usage.py \
  --out ~/Downloads/DSG_CLAUDE_GEMINI_USAGE_DIAGNOSIS.json
```

Upload that JSON separately when convenient. No requests, no raw brief/reasoning text, no API key, no ledger writes. Outputs only status/finish, reported token fields, alias match, and explicitly labeled possible visible-text lengths if present. Tested against synthetic SQLite, not live Mac data. If usage data are absent, do not infer zero. Original gates are preserved. Fresh pilot requires separate approval and a tested isolated launcher.

## Package contents
- DSG_MANUSCRIPT_DRAFT.md — substantive working draft, methods/results/discussion; pending supplements explicitly identified.
- RESEARCH_STRENGTHENING.md — source-verified literature/baseline proposal, new evidence and raw topology plan.
- results/ — actual new diagnostics from 3,887 existing held-out predictions per reader.
- analysis/within_task_diagnostics.py — reproduces the new diagnostic only (already run; no reason to repeat).
- analysis/route_math.py — topology utility tested on illustrative inputs; actual raw schema must be mapped.
- mac/ — two safe one-shot scripts above.

The older strengthening package was not retrievable via filename search here; the new diagnostic is distinct from the documented final pooled subgroup, feature ablation and transfer tables. The new diagnostics use saved calibrated probabilities, not raw graph topology. No standalone new baseline scores or new endpoints were obtained. Recommended additional metric panel is a proposed decision, not a result. Do not submit the draft without completing the remaining audit and filling approved supplements.
