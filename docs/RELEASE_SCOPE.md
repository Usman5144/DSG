# Release scope and provenance

This repository combines the author's collected Mac source and numerical results with earlier archived experiment source and the offline numerical verification artifact. The original Python/shell experiment files are preserved without algorithmic changes. The quick-start reference scorer and verification wrapper are separate from the historical experiment launchers.

The main results and published baseline outputs are from the collected Mac release inspection; STRUCT, topology, strengthening, P0/P1 and published baseline implementation files come from saved experiment archives. Some original protocols describe earlier study stages. Do not interpret them as new or re-run results.

The original production configuration, model caches, input archives containing raw text, API logs and blind-review key/templates are omitted. Scripts that require those inputs are included for inspection but cannot be fully executed from this snapshot alone. The original extended API queue orchestration is included in experiments/production_queue/. The final consolidation wrapper and private run-specific inputs are not included. The P1 paired diagnostic source retains its original relative layout assumptions, and is an archival script rather than a quick-start command. Hashes within old manifests refer to original input archives, not newly generated files. No synthetic result is substituted for missing original material.

The `results/` files retain all evaluated metrics and earlier objective definitions to preserve scientific provenance, including supplementary comparisons not shown in the final paper. Checks use the frozen observations and do not establish full end-to-end generation reproducibility or human-validated sufficiency.
