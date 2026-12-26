# Complete only P0
Same 200 frozen cases, 157 reference tasks, original audit prompts and analysis. No P1, generation or main-study scoring. No API request was made in preparing this package. Run on Mac with the existing DSG venv.
```bash
cd ~/ACL2027/DSG/DSG_FULL_STUDY
caffeinate -i .venv/bin/python -u ~/Downloads/DSG_P0_FINISH_V1/finish.py
```
Enter your approved OpenAI-compatible gateway base URL, three distinct model-family IDs, and API key (hidden locally, never stored). Choose models independently of outcomes and ideally outside the main ten generators. Review the prompts and permissions before sending blinded inputs. Keep PRIVATE_key.json confidential. The single-gateway runner assumes one credential authorizes all three models; for different gateways use the original audit.py directly. The exact gateway aliases, access rights, prices and response compatibility are not verified here.
The program validates saved batches, prompts for pilot and full-run authorization, freezes A/B before C, records decomposition review provenance, and exports DSG_P0_AUDIT_RESULTS.zip. Single-model decomposition must not be described as independently adjudicated. Human annotation is a separate path requiring applicable ethics guidance.
Ctrl+C to pause; execute the same command to resume, with the same configuration. Failed batches remain uncommitted; no retries, fallback models or token-limit changes. A failed request can still incur charges. For a persistent failure, send the traceback (no secrets). The default total is 240 requests; exact costs and runtime depend on models and gateway. 
