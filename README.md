# PhishGuard 2.0 | AI & Security
A defensive research prototype combining traditional machine learning, pretrained LLM semantic analysis, passive email/URL forensics, explainable AI and robustness evaluation.

## Quick start
Python 3.11 recommended. From the repository root:
```bash
python -m venv .venv
# Activate: source .venv/bin/activate (Windows: .venv\Scripts\Activate.ps1)
pip install -r requirements.txt
python demo_data.py
python train.py --email data/demo/email.csv --url data/demo/url.csv --demo
python research.py
python robustness.py
streamlit run app.py
```
For explicit local synthetic mode, set PHISHGUARD_ALLOW_DEMO=1 before starting Streamlit (PowerShell: $env:PHISHGUARD_ALLOW_DEMO='1'). The hosted app instead loads the real-data deployment-models bundle; see docs/deployment.md. Synthetic smoke-test data are not suitable for estimating real phishing detection accuracy. No raw data or trained models are committed.

## Research benchmark
```bash
pip install -r requirements-research.txt
python prepare_data.py --per-class 2000
python train.py --email data/real/email.csv --url data/real/url.csv --algorithms logistic forest xgboost
python research.py
python robustness.py
```
The downloader obtains only official corpus files, not submitted links. The UCI PhiUSIIL label convention is inverted. The email mirror has noisy phishing/spam labels. Supply a better verified canonical CSV with --email-csv or --url-csv (text,label; 0 legitimate, 1 phishing). Manifest includes hashes and counts. Prefix-based email grouping is approximate. URL group splitting uses a bundled public suffix list. See docs/course-report.md.

## LLM and hybrid comparison
```bash
pip install -r requirements-llm.txt
python research.py --llm-model Qwen/Qwen2.5-1.5B-Instruct --llm-limit 100 --out results/hybrid.json
python robustness.py --llm-model Qwen/Qwen2.5-1.5B-Instruct --out results/llm-robustness.json
```
Model weights download on first use. CPU inference may be slow. Set --llm-limit 0 for full validation/test. The research script selects fusion weights and binary thresholds on validation data only; the scanner itself uses fixed thresholds and weights. Reports include ROC, F1, precision, recall, false positive rate, Brier score, uncertainty frequency and LLM coverage. LLM comparisons are withheld if any predictions fail. The external AI-generated benchmark can be provided via robustness.py --corpus path.csv, with documented provenance.

## Dashboard and security
Six pages: overview, email, URL, performance, adversarial lab and threat intelligence. Optional SHAP probability attributions with research dependencies. Authentication header claims are unverified, and mixed script detection is heuristic. RDAP age accepts supplied JSON; reputation accepts an offline trusted domain list. The app never fetches submitted links or executes attachments. Exported reports may include sensitive URLs; keep private. Only load trusted local joblib models. No production protection claims.

## Automated research
GitHub Actions CI runs unit tests and synthetic smoke evaluation. Real dataset research workflow trains on public corpora; manually run it with the LLM option for a limited matched CPU pilot. Download aggregate result artifacts and copy JSON files into results/ to visualize them; raw emails and URLs are not uploaded. Actual workflow status, not code presence, determines which experiments succeeded.

## Academic materials
- docs/course-report.md — research methodology, threat model, references, limitations.
- docs/demo-script.md — classroom presentation walkthrough.
- docs/validation.md — original security checklist.

Outstanding until verified: real corpus workflow completion, LLM inference and coverage, browser smoke test, SHAP runtime, verified AI-generated external corpus, calibration and production deployment. No guaranteed grade.
