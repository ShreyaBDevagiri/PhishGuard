import json
import os, importlib.util
from pathlib import Path
import pandas as pd
import streamlit as st
from src.ml import MLDetector
from src.portable import PortableDetector
from src.llm import LLMDetector
from src.hybrid import scan
from src.forensics import email_evidence,url_evidence,rdap_evidence,intel_match
st.set_page_config(page_title='PhishGuard',page_icon='🛡️',layout='wide',initial_sidebar_state='collapsed')
st.title('🛡️ PhishGuard')
st.caption('AI & Security | Email and URL Threat Detection')
@st.cache_resource
def local_ml(): return MLDetector()
@st.cache_data(ttl=120,show_spinner=False)
def published_bundle(): return PortableDetector.download().bundle
@st.cache_resource
def load_llm(): return LLMDetector(os.getenv('PHISHGUARD_LLM_MODEL','Qwen/Qwen2.5-0.5B-Instruct'))
def read(path):
    p=Path(path); return json.loads(p.read_text()) if p.exists() else None
# The hosted app never silently trains or substitutes synthetic models.
active_ml=None; portable_report=None
try:
    with st.spinner('Loading validated public-benchmark model...'):
        bundle=published_bundle()
    active_ml=PortableDetector(bundle)
    portable_report=bundle['report']
    training={'demo':False,'model_family':portable_report['model_family'],'data_sources':bundle['manifest']['sources'],'source_commit':bundle['source_commit'],'created_utc':bundle['created_utc']}
except Exception:
    training=read('models/training_report.json')
    if training and (not training.get('demo') or os.getenv('PHISHGUARD_ALLOW_DEMO')=='1'):
        try: active_ml=local_ml()
        except Exception: active_ml=None

def load_ml():
    if active_ml is None: raise RuntimeError('Real-data model bundle not yet available')
    return active_ml

if active_ml is None:
    st.warning('Validated model bundle is not available yet. Scanning is temporarily disabled; forensic analysis remains available.')
elif training and training.get('demo'):
    st.warning('Local synthetic demo models — not validated on real-world threats.')
else:
    st.caption('● Public benchmark-trained ML models')
llm_available=importlib.util.find_spec('torch') is not None and importlib.util.find_spec('transformers') is not None
def overview():
    st.markdown('### Research objectives')
    a,b,c=st.columns(3)
    a.metric('AI','ML + LLM'); b.metric('Security','Passive forensics'); c.metric('Decision','Hybrid fusion')
    st.markdown('**Pipeline:** email / URL → lexical + semantic features → ML / LLM → risk fusion → evidence and verdict.')
    st.info('No submitted URLs are visited. Scores are not calibrated guarantees; treat suspicious messages as requiring independent review.')
    st.markdown('**Research questions:** Compare ML-only, LLM-only and hybrid F1, ROC-AUC and false-positive rate on identical held-out inputs; assess sensitivity to untrusted instructions.')
    if active_ml is not None and training: st.json(training)
def performance():
    report=portable_report or read('results/hybrid.json') or read('results/research.json')
    if not report: st.info('Validated model performance will appear after the deployment-model workflow publishes its results.')
    else:
        st.warning('Synthetic evaluation only' if report.get('demo') else 'Public benchmark evaluation — source quality and selection limitations apply.')
        for kind in ['email','url']:
            st.subheader(kind.upper()+' benchmark')
            r=report[kind]; rows=[]
            for model in ['ml','llm','hybrid']:
                if model in r:
                    m=r[model]; rows.append({'model':model,**{k:m[k] for k in ['n','accuracy','precision','recall','f1','roc_auc','false_positive_rate','brier']}})
                    with st.expander(model.upper()+' confusion matrix / ROC'):
                        st.dataframe(pd.DataFrame(m['confusion_matrix'],index=['Actual legitimate','Actual phishing'],columns=['Pred legitimate','Pred phishing']))
                        st.line_chart(pd.DataFrame({'FPR':m['roc']['fpr'],'TPR':m['roc']['tpr']}).set_index('FPR'))
            if rows:
                df=pd.DataFrame(rows).set_index('model'); st.dataframe(df); st.bar_chart(df[['precision','recall','f1','roc_auc']])
            st.caption(f"Test LLM coverage: {r['llm_test_coverage']:.0%}")
            if 'comparison_status' in r: st.warning(r['comparison_status'])
def adversarial():
    st.markdown('### Defensive prompt-injection canary tests')
    st.caption('Abstract simulation fixtures only. No live attacks or generation of phishing messages.')
    if not llm_available: st.caption('Live LLM inference is unavailable on this host.')
    from robustness import assess
    enable=st.checkbox('Run actual local LLM (slow)',disabled=not llm_available)
    if st.button('Run controlled tests',disabled=active_ml is None):
        try:
            result=assess(load_ml(),load_llm() if enable else None); st.dataframe(pd.DataFrame(result['cases'])); st.json(result)
        except Exception as e: st.error(f'Lab failed: {type(e).__name__}')
    r=read('results/llm-robustness.json') or read('results/robustness.json')
    if r: st.json(r)
def intelligence():
    st.markdown('### Offline reputation and registration evidence')
    url=st.text_input('URL to inspect'); entries=st.text_area('Trusted domain indicator list (one domain per line)')
    rdap=st.file_uploader('Optional trusted RDAP JSON response',type=['json'])
    if st.button('Inspect evidence'):
        try:
            st.json(url_evidence(url)); st.json(intel_match(url,entries.splitlines()))
            if rdap:
                if rdap.size>1000000: raise ValueError('RDAP record too large')
                st.json(rdap_evidence(json.load(rdap)))
        except Exception as e: st.error(f'Invalid evidence: {type(e).__name__}')
def scanner(kind):
    st.subheader('Email Scanner' if kind=='email' else 'URL Scanner')
    st.caption('Analyze content and technical indicators without opening submitted links.')
    if kind=='email':
        st.caption('Public service: redact confidential or personal information before submitting. Results are advisory.')
        if not llm_available: st.caption('Live LLM inference is unavailable on this host; ML scanning remains available.')
    enable=st.checkbox('Enable local LLM semantic analysis',disabled=not llm_available) if kind=='email' else False
    upload=st.file_uploader('Optional .eml',type=['eml']) if kind=='email' else None
    value=st.text_area('Paste '+kind,height=220)
    if st.button('Analyze',type='primary',disabled=active_ml is None):
        try:
            if upload:
                if upload.size>200000: raise ValueError('File too large')
                value=upload.getvalue().decode('utf-8',errors='replace')
            ml=load_ml(); llm=None
            if enable:
                try: llm=load_llm()
                except Exception: st.warning('LLM unavailable; ML fallback.')
            r=scan(kind,value,ml,llm)
            a,b,c=st.columns(3); a.metric('Verdict',r['classification']); b.metric('Hybrid / ML risk',f"{r['risk_score']:.1%}"); c.metric('Mode',r['mode'])
            st.progress(r['risk_score']); st.write(r['explanation'])
            st.bar_chart(pd.DataFrame({'score':{k:r[k] for k in ['ml_score','llm_score'] if r[k] is not None}}))
            for w in r['warnings']: st.warning(w)
            st.subheader('Forensic evidence'); r['forensics']=email_evidence(value) if kind=='email' else url_evidence(value); st.json(r['forensics'])
            if kind=='url':
                try:
                    from src.explain import explain_url
                    explanation=ml.explain_url(value) if hasattr(ml,'explain_url') else explain_url(ml,value); st.subheader('SHAP feature attribution'); st.bar_chart(pd.DataFrame(explanation['attributions']).set_index('feature')); r['shap']=explanation
                except Exception: st.info('SHAP unavailable; install research dependencies or inspect lexical evidence.')
            st.json(r); st.download_button('Export local report',json.dumps(r,indent=2),'phishguard-report.json','application/json')
        except Exception as e: st.error(f'Analysis failed: {type(e).__name__}. Check model and input.')


def email_scanner(): scanner('email')
def url_scanner(): scanner('url')

# Native Streamlit header navigation: real links, keyboard-accessible, with
# responsive overflow handled by Streamlit rather than custom HTML buttons.
navigation = st.navigation([
    st.Page(overview,title='Overview',default=True),
    st.Page(email_scanner,title='Email Scanner',url_path='email'),
    st.Page(url_scanner,title='URL Scanner',url_path='url'),
    st.Page(performance,title='Model Performance',url_path='performance'),
    st.Page(adversarial,title='Adversarial Lab',url_path='lab'),
    st.Page(intelligence,title='Threat Intelligence',url_path='intelligence'),
],position='top')
navigation.run()
st.divider()
st.caption('PhishGuard · AI & Security | Advisory classifications, not a security guarantee.')
