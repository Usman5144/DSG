# Original Extended Generation Pipeline

This directory contains the original production source
used during the extended multi-generator DSG study.

## Source files

- full_queue.py: full experimental queue orchestration.
- run_claude.py: shared API generation and evaluation.
- strengthen_helpers.py: statistical analysis utilities.
- sweep.py: development-only pilot evaluation.
- test_full_queue.py: original queue tests.
- test_sweep.py: original pilot tests.

The source files are preserved without algorithmic changes.
SHA256SUMS records their released fingerprints.

The launcher retains its original historical filename,
but the model is configured by the experimental queue.

## Reproduction scope

These are historical experimental scripts, not a
standalone reproduction package. Full execution requires
the corresponding frozen input datasets, original run
manifests, reviewed pilot configurations, model checkpoints,
software environment, and authorized API access.

Credentials, private logs, raw prompts, generated texts,
and account-specific information are not distributed.

The repository's offline numerical verification workflow
does not require paid API calls or new model inference.

The final reported panel is defined by the frozen
consolidation manifest and numerical outputs, rather than
the full candidate queue.
