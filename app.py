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
from src import ui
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
    st.header('About PhishGuard')
    st.write('PhishGuard combines machine learning, email and URL forensics, and optional language-model analysis to help identify phishing threats.')
    if portable_report:
        c1,c2,c3=st.columns(3)
        c1.metric('Email test accuracy',f"{portable_report['email']['ml']['accuracy']:.2%}")
        c2.metric('URL test accuracy',f"{portable_report['url']['ml']['accuracy']:.2%}")
        c3.metric('Held-out test records',portable_report['email']['ml']['n']+portable_report['url']['ml']['n'])
        st.caption('Measured on held-out public benchmark records. Performance may differ on new threats.')
    st.subheader('How it works')
    for heading,desc in [('1. Inspect the input','Extract email text, sender information, links and URL characteristics.'),('2. Assess the risk','Trained ML models estimate phishing risk. An LLM can add semantic analysis when available.'),('3. Explain the result','Show a risk estimate, verdict and technical evidence. Submitted links are never opened.')]:
        with st.container(border=True): st.markdown('**'+heading+'**'); st.write(desc)
    st.subheader('Research and evaluation')
    st.write('The course project compares ML, LLM and hybrid detection and examines sensitivity to untrusted instructions.')
    with st.expander('Training data and model details'):
        if training:
            st.write(training.get('model_family','Local trained classifier'))
            for kind,source in training.get('data_sources',{}).items():
                st.markdown('**'+kind.title()+' dataset**'); ui.fields(source)
            if training.get('source_commit'): st.caption('Model source commit: '+training['source_commit'][:12])
        st.write('Live language-model inference: '+('Dependencies installed; runtime must be verified' if llm_available else 'Not available on this host'))
    st.markdown('[Source code and research documentation](https://github.com/ShreyaBDevagiri/PhishGuard)')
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
            result=assess(load_ml(),load_llm() if enable else None); ui.robustness_table(result)
        except Exception as e: st.error(f'Lab failed: {type(e).__name__}')
    r=read('results/llm-robustness.json') or read('results/robustness.json')
    if r: ui.robustness_table(r)
def intelligence():
    st.markdown('### Offline reputation and registration evidence')
    url=st.text_input('URL to inspect'); entries=st.text_area('Trusted domain indicator list (one domain per line)')
    rdap=st.file_uploader('Optional trusted RDAP JSON response',type=['json'])
    if st.button('Inspect evidence'):
        try:
            st.subheader('URL evidence'); ui.evidence(url_evidence(url))
            st.subheader('Reputation match'); ui.evidence(intel_match(url,entries.splitlines()))
            if rdap:
                if rdap.size>1000000: raise ValueError('RDAP record too large')
                st.subheader('Registration evidence'); ui.evidence(rdap_evidence(json.load(rdap)))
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
            ui.verdict(r)
            st.subheader('Forensic evidence')
            r['forensics']=email_evidence(value) if kind=='email' else url_evidence(value)
            ui.evidence(r['forensics'])
            if kind=='url':
                try:
                    from src.explain import explain_url
                    explanation=ml.explain_url(value) if hasattr(ml,'explain_url') else explain_url(ml,value); st.subheader('SHAP feature attribution'); st.bar_chart(pd.DataFrame(explanation['attributions']).set_index('feature')); r['shap']=explanation
                except Exception: st.info('SHAP unavailable; install research dependencies or inspect lexical evidence.')
            with st.expander('Download technical report'):
                st.caption('For researchers: includes structured evidence and scores. May contain sensitive submitted URLs.')
                st.download_button('Download report (JSON)',json.dumps(r,indent=2),'phishguard-report.json','application/json')
        except Exception as e: st.error(f'Analysis failed: {type(e).__name__}. Check model and input.')


def email_scanner(): scanner('email')
def url_scanner(): scanner('url')

# Native Streamlit header navigation: real links, keyboard-accessible, with
# responsive overflow handled by Streamlit rather than custom HTML buttons.
navigation = st.navigation([
    st.Page(email_scanner,title='Email Scanner',default=True),
    st.Page(url_scanner,title='URL Scanner',url_path='url'),
    st.Page(performance,title='Model Performance',url_path='performance'),
    st.Page(adversarial,title='Adversarial Lab',url_path='lab'),
    st.Page(intelligence,title='Threat Intelligence',url_path='intelligence'),
    st.Page(overview,title='Overview',url_path='overview'),
],position='top')
navigation.run()
st.divider()
st.caption('PhishGuard · AI & Security | Advisory classifications, not a security guarantee.')
