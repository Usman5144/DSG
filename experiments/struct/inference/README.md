# DSG-STRUCT frozen local inference
Unzip into Downloads, run:
```bash
cd ~/ACL2027/DSG/DSG_FULL_STUDY
caffeinate -i .venv/bin/python -u ~/Downloads/DSG_STRUCT_EVAL_V1/run.py
```
No model internet downloads. All five existing pinned local checkpoint paths resolved before scoring. No modification of original study or Python environment. New checkpoint database only under results_dsg_struct_v1; Ctrl+C and same command resumes. If local assets or NLI label mapping fail, paste log; no automatic substitutions. To run just the operational pilot add --pilot-only. Then omit it to resume. Upload ~/Downloads/DSG_STRUCT_INFERENCE_RESULTS.zip. New inference only; analysis of saved output follows. Actual neural execution on Mac is not yet verified. The primary analysis and reporting rules are in PROTOCOL.md; the fixed cohort is in tasks.jsonl and freeze.json.
