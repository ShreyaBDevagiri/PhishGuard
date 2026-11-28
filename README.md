# PhishGuard
Defensive hybrid email and URL phishing detection research prototype. Python, scikit-learn, optional XGBoost, Qwen instruction model and Streamlit. No submitted links are fetched. Do not rely on this research prototype as a production security filter.

## Quick start (Python 3.11)
```bash
python -m venv .venv
source .venv/bin/activate # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python demo_data.py
python train.py --email data/demo/email.csv --url data/demo/url.csv --demo
python evaluate.py
streamlit run app.py
```
Demo fixtures are intentionally repetitive, synthetic and NOT suitable for estimating real-world performance. The demo models are regenerated locally; raw datasets and model files are excluded from Git. For local LLM inference, run `pip install -r requirements-llm.txt`, then enable the LLM checkbox. Model weights download on first use; CPU inference may be slow. `python evaluate.py --llm` evaluates all three approaches (requires successful LLM output on all validation/test examples). Actual model inference was not verified in the build environment.

## Real data
Prepare two CSVs with `text,label` columns. `text` is the raw email (including headers if available) or complete URL; `label` is 0 for verified legitimate or 1 for verified phishing. Optional `group` identifies related emails/campaigns or registrable domains for group-disjoint splits. Provide it for credible evaluation; inspect class balance after splitting. Do not equate spam with phishing or popular domains with safe URLs. Keep source/date/license/provenance records. Suggested sources: https://phishtank.org/ (phishing URLs), https://tranco-list.eu/ (candidate benign domains), https://spamassassin.apache.org/old/publiccorpus/ (ham/spam, not a phishing ground truth), and a separately validated phishing email corpus. Do not visit live malicious URLs. Use only datasets you are authorized to use. No real corpus is bundled.
```bash
python train.py --email data/email.csv --url data/url.csv
python evaluate.py --llm
```
Optional XGBoost: `pip install xgboost` and add `--algorithms logistic forest xgboost` to training. Training chooses model using validation F1, not test F1. Exact duplicates removed; group split optional. Near-duplicate detection, temporal split and probability calibration remain research tasks. Do not interpret raw scores as calibrated probabilities. Review thresholds before deployment. The dashboard uses fixed 0.3/0.7 cutoffs and 60/40 ML/LLM weights; evaluation separately chooses binary thresholds on validation data.

## Architecture
`features.py` parses URLs and MIME email (no attachment execution); `ml.py` trains/scores separate classifiers; `llm.py` validates structured local model output; `hybrid.py` combines max email/URL ML risk with LLM risk, falling back to ML if the LLM fails; `app.py` shows classification, scores, indicators and downloadable JSON. `evaluate.py` reports per-class precision, recall, F1, accuracy, confusion matrices, suspicious frequency and latency. LLM instructions are untrusted-data separation, not a guaranteed prompt-injection defense. Raw inputs are not persisted by the app; exported reports may contain sensitive URLs. Load only trusted joblib artifacts.

## Tests and GitHub Actions
```bash
python -m pytest -q
```
GitHub Actions runs unit tests, demo training and evaluation on pushes and pull requests. Synthetic evaluation reports are uploaded as workflow artifacts. Never commit tokens or private email corpora.

## Remaining validation
Real-corpus ingestion, actual LLM integration run, Streamlit browser smoke test, adversarial robustness evaluation, advanced registration age/RDAP, SHAP, calibration, and production deployment remain unverified or unimplemented. The demo is not evidence that hybrid beats ML.
