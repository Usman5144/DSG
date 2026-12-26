# DSG full evaluation study v1

**One full-size experiment, not another paid probe.** This is an independent, evaluation-centered successor to the closed ContractNLI feasibility study. It does not modify any prior data, code, results, or conclusions. All archived results remain exploratory and AI-assisted.

## Run

Extract this folder into `~/ACL2027/DSG`. From that directory:

```bash
bash DSG_FULL_STUDY/run_full.sh local
```

This command creates an isolated Python environment, retrieves the original FEVER and SciFact releases and open model checkpoints, freezes dataset and model manifests, runs the full controlled and natural-response study, computes all baseline comparisons, and exports results. It does not use RelayRouter or any paid API. It needs Internet for initial software, corpus and model downloads, disk space for the FEVER Wikipedia archive and several model checkpoints (allow substantial free storage; roughly tens of GB, not a measured exact size), and sustained local inference compute. Apple Silicon MPS is selected where available; CPU can be very slow. Prefer Python 3.11 or 3.12 if installed, by setting `DSG_PYTHON=python3.12` before the command. Actual model loading and full external corpus preparation could not be tested in the development environment. The command is not guaranteed to run on every Mac configuration without dependency adjustments.

The default uses Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct. These are small open models, not frontier models. For a separate full gateway experiment with the prior endpoint aliases, use `bash DSG_FULL_STUDY/run_full.sh gateway`. This is optional, not a second required stage. It uses a different output directory, requires a locally loaded `RELAYROUTER_API_KEY` and one explicit authorization, and can attempt at most 1,260 generation calls (256 requested new tokens each, maximum 322,560 requested output tokens, variable input tokens and actual billing). No paid evaluation or automatic retries. Before selecting this mode, verify actual provider prices, processing permissions and retention settings. Endpoint names remain unauthenticated aliases. Do not run both modes as if they were independent confirmatory replications without specifying the analysis.

A single full invocation covers all selected tasks. After interruptions, run the same command in the same directory and environment. Completed stages are reused; ambiguous paid requests are not resent. Do not delete the database or create a fresh paid run to resolve a failure. Network/model/software availability are external dependencies; the runner fails rather than substitutes another dataset or silently skips a required comparator. It preserves source and result hashes; no upload to the author is automatic.

## What is included

- `PROTOCOL.md`: frozen research questions, cohorts, independent original gold labels, analysis plan, and meaningful-effect criteria.
- `PUBLISHED_BASELINES.md`: exact published formulas/packages vs explicitly adapted comparators and prior-art limitations.
- `core.py`, `data.py`, `experiment.py`, `analysis.py`: full runner, dataset selection, extraction, shared evidence scoring, local inference, calibrated metrics, paired analyses, ablations, resource logs, and resume.
- `historical_results/`: actual recalculation on all 420 archived ContractNLI job records; no synthetic results passed off as observations.
- `MANUSCRIPT_COMPLETION.md`: paper structure and allowed claims conditional on actual results.
- `MANUSCRIPT_EXPLORATORY.md`: previous manuscript unchanged, preserved as research history.
- `TEST_REPORT.txt`: actual 22-test offline report. Corpus-schema tests use artificial fixtures; probability tests use exhaustive enumeration. No external models or dataset dumps were downloaded successfully in this environment. These tests do not validate model semantics, compatibility on your Mac, or paper efficacy.

## Result handoff

Default output: `DSG_FULL_STUDY/results_full_local/`. The final ZIP is `DSG_FULL_STUDY_RESULTS.zip` within that directory. It contains metadata, baseline/reader tables, paired estimates, fits, predictions and the statistical decision. It omits source/answer texts and the raw SQLite database. Keep the full output directory locally for audit. Review any data-sharing or licensing constraints before distributing artifacts. No final publication claim is made until the full run has completed and the outputs are inspected.
