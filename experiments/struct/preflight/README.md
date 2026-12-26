# DSG-STRUCT phase 0
Unzip into Downloads. From existing DSG project, run:
```bash
cd ~/ACL2027/DSG/DSG_FULL_STUDY
.venv/bin/python ~/Downloads/DSG_STRUCT_V1/preflight.py
```
Upload ~/Downloads/DSG_STRUCT_PREFLIGHT.zip. If ambiguous train/dev paths are found, report contains all detected candidates; use --fever-train and --fever-dev with actual verified raw FEVER files (not derived tasks). Existing output is never overwritten; --out can give a new name. The script does not use the network, load models, change original files, or write a database. It collects the full topology-eligible inventory, not a finalized test set. Source text recovery and cohort freeze are required before any inference. See PROTOCOL.md.
