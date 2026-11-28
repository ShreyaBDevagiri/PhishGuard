# PhishGuard 2.0 — AI and Security
## Abstract
PhishGuard combines supervised email/URL classifiers with a pretrained instruction-tuned LLM to support defensive phishing triage. The research compares independent and fused scores, tests untrusted-input handling and exposes passive forensic evidence. Results must be taken from executed benchmark artifacts, not the synthetic smoke tests.

## Research design
RQ1: How do logistic regression, random forest and XGBoost perform? RQ2: Does validation-selected fusion improve held-out F1 or reduce false positives? RQ3: How sensitive are model outputs to inert instruction canaries? An improvement is a hypothesis, not a guaranteed finding.

## Architecture
Input → MIME and lexical parsing → email TF-IDF and URL numeric classifier → optional LLM semantic analysis → max ML score and weighted score fusion → triage verdict, indicators, explanation and report. The two engines are logically independent but currently executed sequentially. Missing LLM results fall back to ML and are reported.

## Datasets and methodology
URL: Prasad & Chandra (2024), PhiUSIIL, UCI #967, CC BY 4.0, DOI 10.1016/j.cose.2023.103545. Invert original labels. Extract only features available from submitted URL text, not webpage-derived columns. Email: zefang-liu/phishing-email-dataset, LGPL-3.0, a mirror of Kaggle Cyber Cop's corpus. Its labels include spam-like examples; treat as a noisy benchmark, not independently verified phishing ground truth. Do not publish raw text or URLs. Prefer a validated institution-approved corpus using --email-csv. Exact duplicates/conflicts removed; domain groups for URLs, normalized-prefix hash groups for emails (heuristic, not true campaign IDs). Sampling is seeded. Model selection and fusion tuning use validation only. Test data remain held out. Group splits may produce unequal class ratios; inspect them. An external temporal benchmark and independent manual label audit remain limitations.

## Security analysis and threat model
Assets: user email privacy, classification integrity, safe execution. Threats: social engineering, deceptive URLs, spoofed headers, malicious attachments, prompt injection, distribution shift. Controls: passive parsing, no network requests to user-supplied addresses, no attachment execution, untrusted-message separation, strict JSON validation, bounded input, local inference, fallback, offline reputation and supplied RDAP age. SPF/DKIM/DMARC claims are not cryptographic verification. Mixed scripts are an indicator, not proof of a homograph. SHAP uses illustrative baseline URLs and explains model output, not causal phishing evidence. No production blocking.

## Experiments and results
Run CI and Real dataset research workflows. Report counts and provenance from manifest, selected models, ROC-AUC, average precision, F1, false positives, confusion matrices, Brier score (calibration diagnostic, not calibration), latency, LLM coverage and hybrid weights. Present the full ML benchmark separately from the limited matched LLM pilot. If LLM coverage is incomplete, do not compare incomplete subsets as if they were identical. The dashboard reads the generated JSON. No real-data results are claimed before the workflow actually succeeds.

## AI security lab
Run robustness.py with and without the LLM. Canaries are inert abstract test data, not optimized evasion attacks. Record classification changes and valid-output coverage. Optionally use a separately licensed, labeled and held-out pre-existing AI-generated corpus via --corpus; document provenance and avoid live targets. The fixtures alone do not establish resilience to AI-generated phishing.

## Limitations and ethics
No external sender authentication verification, live reputation queries, online domain registration retrieval, calibrated probabilities, malware analysis or production deployment. Domain age is computed from supplied RDAP records. The LLM may hallucinate or follow input instructions; strict validation is not proof of semantic robustness. Do not open malicious URLs. Avoid sharing sensitive reports. Document actual results and negative findings.

## References
- https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset
- https://huggingface.co/datasets/zefang-liu/phishing-email-dataset
- https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- https://shap.readthedocs.io/
- RFC 8601 Authentication-Results; RFC 7489 DMARC; RFC 7208 SPF; RFC 6376 DKIM; RFC 9083 RDAP JSON.
