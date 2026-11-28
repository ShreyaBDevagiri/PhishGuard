import json
import subprocess, sys, os
from pathlib import Path
import pandas as pd
import streamlit as st
from src.ml import MLDetector
from src.llm import LLMDetector
from src.hybrid import scan
from src.forensics import email_evidence,url_evidence,rdap_evidence,intel_match
st.set_page_config(page_title='PhishGuard',page_icon='🛡️',layout='wide')
st.title('🛡️ PhishGuard')
st.caption('AI & Security | Email and URL Threat Detection')
@st.cache_resource
def load_ml(): return MLDetector()
@st.cache_resource
def load_llm(): return LLMDetector(os.getenv('PHISHGUARD_LLM_MODEL','Qwen/Qwen2.5-0.5B-Instruct'))
def read(path):
    p=Path(path); return json.loads(p.read_text()) if p.exists() else None
@st.cache_resource
def prepare_demo():
    if not all(Path('models',k+'.joblib').exists() for k in ('email','url')):
        subprocess.run([sys.executable,'demo_data.py'],check=True)
        subprocess.run([sys.executable,'train.py','--email','data/demo/email.csv','--url','data/demo/url.csv','--demo'],check=True)
    if not Path('results/research.json').exists():
        subprocess.run([sys.executable,'research.py'],check=True)
    return True
st.info('Hosted demo: use fictional test messages only. Do not submit confidential emails.')
with st.spinner('Preparing demonstration models and metrics...'):
    try: prepare_demo()
    except Exception:
        st.error('Model initialization failed. Review deployment logs.')
        st.stop()
training=read('models/training_report.json')
st.sidebar.markdown('### Analysis Types')
if not training: st.sidebar.warning('Train models before scanning.')
elif training.get('demo'): st.warning('Synthetic demo models — not validated on real-world threats.')
page=st.sidebar.radio('Select a type',['Overview','Email scanner','URL scanner','Hybrid AI & performance','Adversarial lab','Threat intelligence'])
if page=='Overview':
    st.markdown('### Research objectives')
    a,b,c=st.columns(3)
    a.metric('AI','ML + LLM'); b.metric('Security','Passive forensics'); c.metric('Decision','Hybrid fusion')
    st.markdown('**Pipeline:** email / URL → lexical + semantic features → ML / LLM → risk fusion → evidence and verdict.')
    st.info('No submitted URLs are visited. Scores are not calibrated guarantees; treat suspicious messages as requiring independent review.')
    st.markdown('**Research questions:** Compare ML-only, LLM-only and hybrid F1, ROC-AUC and false-positive rate on identical held-out inputs; assess sensitivity to untrusted instructions.')
    if training: st.json(training)
elif page=='Hybrid AI & performance':
    report=read('results/hybrid.json') or read('results/research.json')
    if not report: st.info('Run python research.py after training, then optionally --llm-model Qwen/Qwen2.5-1.5B-Instruct.')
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
elif page=='Adversarial lab':
    st.markdown('### Defensive prompt-injection canary tests')
    st.caption('Abstract simulation fixtures only. No live attacks or generation of phishing messages.')
    from robustness import assess
    enable=st.checkbox('Run actual local LLM (slow)')
    if st.button('Run controlled tests'):
        try:
            result=assess(load_ml(),load_llm() if enable else None); st.dataframe(pd.DataFrame(result['cases'])); st.json(result)
        except Exception as e: st.error(f'Lab failed: {type(e).__name__}')
    r=read('results/llm-robustness.json') or read('results/robustness.json')
    if r: st.json(r)
elif page=='Threat intelligence':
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
else:
    kind='email' if page=='Email scanner' else 'url'
    enable=st.checkbox('Enable local LLM semantic analysis') if kind=='email' else False
    upload=st.file_uploader('Optional .eml',type=['eml']) if kind=='email' else None
    value=st.text_area('Paste '+kind,height=220)
    if st.button('Analyze',type='primary'):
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
                    explanation=explain_url(ml,value); st.subheader('SHAP feature attribution'); st.bar_chart(pd.DataFrame(explanation['attributions']).set_index('feature')); r['shap']=explanation
                except Exception: st.info('SHAP unavailable; install research dependencies or inspect lexical evidence.')
            st.json(r); st.download_button('Export local report',json.dumps(r,indent=2),'phishguard-report.json','application/json')
        except Exception as e: st.error(f'Analysis failed: {type(e).__name__}. Check model and input.')
