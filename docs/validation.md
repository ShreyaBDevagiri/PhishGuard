# Evaluation and security checklist
- Record corpus versions, licenses, labels and dates; use campaign/domain groups and check all splits contain both classes.
- Compare ML only, LLM only and hybrid on identical held-out emails. Report confusion matrices, precision, recall, F1, accuracy, false positive rate and uncertain outcomes. Report LLM failure rate and runtime. Do not select thresholds on test data.
- Verify benign password reset, ordinary messages, phishing without links, suspicious links, malformed input, model failures and prompt injection attempts using inert, authorized fixtures.
- For robustness, use a separately labeled authorized synthetic corpus with no live targets, links or real credentials; compare against held-out human-authored samples. Do not claim robustness until measured.
- Never open submitted URLs; domain registration age is deferred. No attachments are executed. Do not log email contents.
