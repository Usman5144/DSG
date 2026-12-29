# Decision Sufficiency Graphs (DSG)

Research code and numerical artifact accompanying **Decision Sufficiency Graphs: Evaluating Evidence Preservation Beyond Atomic Coverage**.

DSG represents sufficient evidence as alternative sets of required units, and computes the probability of preserving at least one complete route. The exact computation treats a shared unit as the same Bernoulli variable across routes, conditional on the stated product distribution over units.

## Quick start (offline verification)

Python 3.12 was used for validation, with NumPy, pandas, SciPy and scikit-learn. Install the lightweight dependencies once, then run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The verification itself does not download model weights, use credentials, generate text or call external APIs. The installation step may require package index access.

## Example

```python
from dsg import exact_dsg, independent_union
routes = [["A", "B"], ["A", "C"]]
p = {"A": 0.5, "B": 0.6, "C": 0.7}
print(exact_dsg(routes, p))         # 0.44
print(independent_union(routes, p)) # 0.545
```

The original study implementation of exact aggregation is `experiments/main/core.py::union_prob`. The standalone `dsg/` package is a lightweight reference implementation. Both are tested.

## Repository structure

| Path | Contents |
|---|---|
| `dsg/`, `tests/` | Reference scorer and mathematical tests |
| `experiments/main/` | Original data preparation, DSG scoring, generation, analysis, and unit tests |
| `experiments/struct/` | Original structural cohort, inference and offline analysis scripts |
| `experiments/topology/` | Original topology diagnostics |
| `experiments/strengthening/` | Original within-task and route diagnostic scripts |
| `experiments/published_baselines/` | Original supplementary baseline pipeline |
| `experiments/p0/`, `experiments/p1/` | Original semantic audit and alternative coverage-judge source |
| `results/` | Frozen numerical outputs from the main and additional studies |
| `analysis/`, `data/` | Offline paired and frozen numerical reproduction, and audit summaries |
| `docs/` | Supplementary technical material and release scope |

## Reproducibility scope

The main FEVER/SciFact evaluation contains 210 controlled pairs and 3,887 common held-out natural generations from ten generators. The STRUCT replication uses FEVER overlapping routes. Main and supplementary statistical outputs are retained from their original study stages. Some historical files contain earlier exploratory hypotheses, comparator names and prespecified decision criteria; those are preserved as archival provenance, not presented as final manuscript claims.

The quick start verifies selected numerical findings from fixed inputs alongside original and reference scorer tests. The original experimental modules are historical research scripts, not a single turnkey reproduction pipeline. They require the corresponding benchmark inputs, run-specific manifests, saved raw response/score archives, checkpoints, and environments. Some Mac launchers have historical default paths and must be configured before use. The original extended production queue is included in experiments/production_queue/. The final consolidation orchestration and private run-specific inputs are not included. No paid or neural inference was rerun in preparing this release. See [release scope](docs/RELEASE_SCOPE.md).

Raw source text, generated briefs, private assessor inputs and unblinding artifacts, model weights, environment caches and credentials are not distributed. Obtain FEVER and SciFact from their original sources and follow their terms. Published baseline implementations and checkpoints are external dependencies, not vendored. Numerical prediction files retain benchmark identifiers. The P1 SQLite export contains score IDs, statuses and probability arrays only. A project license should be selected by the authors before public release.
