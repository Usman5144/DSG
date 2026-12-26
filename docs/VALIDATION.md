# Release validation

- Original main study unit tests: **22 passed**.
- Reference scorer and new original/reference equivalence test: **6 passed** (200 random route configurations in the equivalence test).
- Frozen paired and predictor diagnostics: **passed**.
- Original Python source compilation: **passed**.
- Pattern-based screening for common credential formats, author names, personal absolute paths and email addresses: no matches in released plain-text files. This screening is not a comprehensive security guarantee.
- No model inference, API calls, or full end-to-end experimental replication performed for release validation.
