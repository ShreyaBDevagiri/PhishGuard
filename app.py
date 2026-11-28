import json
from pathlib import Path
import streamlit as st
from src.ml import MLDetector
from src.llm import LLMDetector
from src.hybrid import scan
st.set_page_config(page_title='PhishGuard',page_icon='🛡️')
st.title('PhishGuard'); st.caption('Defensive email and URL analysis • never visits submitted URLs')
@st.cache_resource
def load_ml(): return MLDetector()
@st.cache_resource
def load_llm(): return LLMDetector()
report=Path('models/training_report.json')
if report.exists() and json.loads(report.read_text()).get('demo'): st.warning('Synthetic demo models: NOT validated for real-world phishing detection.')
mode=st.sidebar.radio('Page',['Scanner','Model performance'])
if mode=='Model performance':
    for path in [report,Path('results/evaluation.json')]:
        if path.exists(): st.json(json.loads(path.read_text()))
        else: st.info(f'{path.name} not generated yet')
    st.stop()
kind=st.radio('Input type',['email','url'],horizontal=True)
use_llm=st.checkbox('Enable local LLM (downloads model on first use)',value=False) if kind=='email' else False
uploaded=st.file_uploader('Optional .eml file',type=['eml']) if kind=='email' else None
value=st.text_area('Paste email or URL',height=180)
if st.button('Analyze',type='primary'):
    try:
        if uploaded: value=uploaded.getvalue().decode('utf-8',errors='replace')
        ml=load_ml(); llm=None
        if use_llm:
            try: llm=load_llm()
            except Exception: st.warning('Could not load LLM; using ML only.')
        result=scan(kind,value,ml,llm)
        st.subheader(result['classification']); st.metric('Risk score',f"{result['risk_score']:.1%}"); st.progress(result['risk_score']); st.caption(result['mode']); st.write(result['explanation'])
        for warning in result['warnings']: st.warning(warning)
        st.json(result); st.download_button('Download report',json.dumps(result,indent=2),'phishguard-report.json','application/json')
    except Exception as e: st.error(f'Analysis failed: {type(e).__name__}. Check input and model installation.')
