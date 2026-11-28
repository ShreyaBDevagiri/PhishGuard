import json
import os, importlib.util
from pathlib import Path
import pandas as pd
import streamlit as st
from src.ml import MLDetector
from src.portable import PortableDetector
from src.hybrid import scan
from src.url_policy import assess_url
from src.forensics import email_evidence,url_evidence,rdap_evidence,intel_match
from src import ui
st.set_page_config(page_title='PhishGuard',page_icon='🛡️',layout='wide',initial_sidebar_state='collapsed')
@st.cache_resource
def local_ml(): return MLDetector()
@st.cache_data(ttl=120,show_spinner=False)
def published_bundle(): return PortableDetector.download().bundle
@st.cache_resource
def load_llm():
    from src import llm as backend
    if importlib.util.find_spec('llama_cpp') is not None:
        compact=getattr(backend,'CompactLLMDetector',None)
        if compact is not None: return compact()
    if importlib.util.find_spec('torch') is not None and importlib.util.find_spec('transformers') is not None:
        return backend.LLMDetector(os.getenv('PHISHGUARD_LLM_MODEL','Qwen/Qwen2.5-0.5B-Instruct'))
    raise RuntimeError('Optional language-model runtime unavailable')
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

llm_available=importlib.util.find_spec('llama_cpp') is not None or (importlib.util.find_spec('torch') is not None and importlib.util.find_spec('transformers') is not None)
def overview():
    st.markdown('<div class="pg-kicker">About the project</div>',unsafe_allow_html=True)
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
    st.markdown('<div class="pg-kicker">Research &amp; evaluation</div>',unsafe_allow_html=True)
    st.header('Model Performance')
    st.caption('See how accurately PhishGuard identifies phishing on held-out test data.')
    report=portable_report or read('results/hybrid.json') or read('results/research.json')
    if not report:
        st.info('Model evaluation results are not available yet.')
        return
    if report.get('demo'):
        st.warning('Synthetic evaluation only')
    else:
        st.caption('Public benchmark results for the underlying ML models · URL triage policy is separate; performance on new threats may differ.')
    left,right=st.columns(2,gap='large')
    for col,kind,title in [(left,'email','Email detection'),(right,'url','URL detection')]:
        r=report.get(kind,{})
        m=r.get('ml')
        if not m: continue
        with col:
            with st.container(border=True):
                st.subheader(title)
                st.metric('Test accuracy',f"{m['accuracy']:.2%}")
                x,y=st.columns(2)
                x.metric('F1 score',f"{m['f1']:.2%}")
                y.metric('Test samples',m['n'])
                st.caption('Accuracy measures correct classifications; F1 balances precision and recall.')
    st.subheader('Explore evaluation details')
    st.caption('Choose a detector to inspect its full evaluation. Technical charts are optional.')
    kind=st.segmented_control('Detector',['Email','URL'],default='Email',key='performance_detector',label_visibility='collapsed')
    r=report.get((kind or 'Email').lower(),{})
    with st.expander('Detailed metrics and model comparison'):
        rows=[]
        for model in ('ml','llm','hybrid'):
            if model not in r: continue
            m=r[model]
            rows.append({'Model':{'ml':'ML','llm':'LLM','hybrid':'Hybrid'}[model],'Test samples':m['n'],'Accuracy':f"{m['accuracy']:.2%}",'Precision':f"{m['precision']:.2%}",'Recall':f"{m['recall']:.2%}",'F1 score':f"{m['f1']:.2%}",'ROC-AUC':f"{m['roc_auc']:.3f}",'False positive rate':f"{m['false_positive_rate']:.2%}",'Brier score':f"{m['brier']:.3f}"})
        if rows: st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.caption('Precision: how often phishing alerts are correct. Recall: how many phishing cases are detected. ROC-AUC: ability to separate classes. Brier score: squared probability error (lower is better).')
        if 'llm' not in r: st.caption('This report contains ML results only; it does not establish hybrid performance.')
        if 'comparison_status' in r: st.write(r['comparison_status'])
    with st.expander('Confusion matrix and ROC curve'):
        available=[k for k in ('ml','llm','hybrid') if k in r]
        if available:
            model=st.selectbox('Model',available,format_func=lambda k:{'ml':'Machine learning','llm':'Language model','hybrid':'Hybrid'}[k],key='performance_model')
            m=r[model]
            st.markdown('**Confusion matrix**')
            st.dataframe(pd.DataFrame(m['confusion_matrix'],index=['Actual legitimate','Actual phishing'],columns=['Predicted legitimate','Predicted phishing']),use_container_width=True)
            st.markdown('**ROC curve**')
            st.line_chart(pd.DataFrame({'False positive rate':m['roc']['fpr'],'True positive rate':m['roc']['tpr']}).set_index('False positive rate'))
            st.caption('The confusion matrix shows correct and incorrect predictions at the selected evaluation threshold.')
    with st.expander('Benchmark methodology and limitations'):
        st.write('Evaluation uses held-out records, separate from training. The deployed model is evaluated independently from the research model comparison. Results depend on corpus quality and sampling.')
        st.caption('Live LLM inference availability is separate from offline research evaluation.')
        if report.get('llm_model') and (kind or 'Email')=='Email' and 'llm_test_coverage' in r:
            st.write(f"LLM response coverage: {r['llm_test_coverage']:.1%}")
        else: st.caption('Language model: not used in this ML-only evaluation.')
        if report.get('model_family'): st.write(report['model_family'])
        if r.get('calibration'):
            c=r['calibration']; st.write(c['method']); st.caption(f"Held-out Brier score before calibration: {c['raw_test_brier']:.4f}; after: {c['calibrated_test_brier']:.4f}. Lower is better.")
        st.download_button('Download evaluation report',json.dumps(report,indent=2),'phishguard-evaluation.json','application/json')
    with st.expander('Language model and hybrid research'):
        pilot=read('docs/benchmarks/llm-pilot.json')
        try:
            from urllib.request import urlopen
            with urlopen('https://raw.githubusercontent.com/ShreyaBDevagiri/PhishGuard/research-results/hybrid.json',timeout=5) as response:
                raw=response.read(1000001)
            if len(raw)<=1000000:
                candidate=json.loads(raw)
                if candidate.get('demo') is False and candidate.get('llm_model') and 'email' in candidate: pilot=candidate
        except Exception: pass
        if pilot:
            e=pilot['email']; n=e['test_n']; coverage=e['llm_test_coverage']
            st.caption('Offline email pilot · '+pilot['llm_model']+' · Separate from deployed ML benchmark.')
            c1,c2,c3=st.columns(3)
            c1.metric('Valid LLM responses',f"{coverage:.1%}")
            c2.metric('Test emails',n)
            c3.metric('Valid results',f"{round(coverage*n)} / {n}")
            st.caption(f"Validation response coverage: {e['llm_validation_coverage']:.1%}. Coverage measures valid outputs, not accuracy.")
            rows=[]
            for key,title in [('ml','ML only'),('llm','LLM only'),('hybrid','Hybrid'),('hybrid_fallback','Hybrid with ML fallback')]:
                if key in e:
                    m=e[key]; rows.append({'Approach':title,'Test emails':m['n'],'Accuracy':f"{m['accuracy']:.1%}",'F1 score':f"{m['f1']:.1%}"})
            if rows: st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
            if e.get('comparison_status'): st.caption(e['comparison_status'])
            if 'paired_valid' in e:
                st.markdown('**Matched valid-response subset (selection bias possible)**')
                st.dataframe(pd.DataFrame([{'Approach':k,'Test emails':m['n'],'Accuracy':f"{m['accuracy']:.1%}",'F1 score':f"{m['f1']:.1%}"} for k,m in e['paired_valid'].items()]),hide_index=True,use_container_width=True)
            if 'hybrid_fallback' in e and 'ml' in e:
                delta=e['hybrid_fallback']['accuracy']-e['ml']['accuracy']
                st.caption(f'Hybrid fallback accuracy difference vs ML: {delta*100:+.1f} percentage points on this small pilot. Hybrid is not assumed to improve detection.')
            st.caption('Live LLM inference on the hosted application is separate from this completed offline experiment.')
            if pilot.get('source_run'): st.markdown(f"[Benchmark workflow](https://github.com/ShreyaBDevagiri/PhishGuard/actions/runs/{int(pilot['source_run'])})")
        else: st.info('No language-model benchmark has been published yet.')
def adversarial():
    st.markdown('<div class="pg-kicker">AI security</div>',unsafe_allow_html=True)
    st.header('Adversarial Lab')
    st.write('Test how the detector responds to controlled, untrusted instructions.')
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
    st.markdown('<div class="pg-kicker">Domain investigation</div>',unsafe_allow_html=True)
    st.header('Threat Intelligence')
    st.caption('Inspect URL structure, compare an offline domain list and review supplied registration records.')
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
    st.markdown('<div class="pg-kicker">Threat analysis</div>',unsafe_allow_html=True)
    st.header('Email Scanner' if kind=='email' else 'URL Scanner')
    st.caption('Inspect suspicious messages and links without visiting their destinations.')
    main,help_col=st.columns([2.2,1],gap='large')
    with main:
        with st.container(border=True):
            st.subheader('Analyze an email' if kind=='email' else 'Analyze a URL')
            if kind=='email':
                value=st.text_area('Email content',height=200,placeholder='Paste the subject, sender details and message here…')
                with st.expander('Upload an email file instead'):
                    upload=st.file_uploader('Email file (.eml)',type=['eml'])
                if llm_available:
                    enable=st.checkbox('Include language-model analysis',help='Runs a local quantized model. First use downloads model weights and may be slow; invalid responses fall back to ML.')
                else:
                    enable=False
            else:
                value=st.text_input('Website address',placeholder='https://example.org')
                upload=None; enable=False
            analyze=st.button('Analyze Email' if kind=='email' else 'Analyze URL',type='primary',disabled=active_ml is None,use_container_width=True)
    with help_col:
        with st.container(border=True):
            st.subheader('Before you scan')
            if kind=='email':
                st.write('Include the subject and sender headers for more useful evidence.')
                st.caption('Redact private or confidential information before submitting.')
                st.markdown('**Analysis engine**')
                st.write('ML + optional LLM' if llm_available else 'Machine learning')
                if not llm_available: st.caption('Live LLM inference is unavailable on this host.')
            else:
                st.write('Paste the address as text. Do not open suspicious links.')
                st.caption('Checks include hostname, obfuscation and URL structure.')
            st.markdown('**Need help?**')
            st.caption('See User Guide in the top navigation.')
    if analyze:
        try:
            if upload:
                if upload.size>200000: raise ValueError('File too large')
                value=upload.getvalue().decode('utf-8',errors='replace')
            ml=load_ml(); llm=None
            if enable:
                try:
                    with st.spinner('Loading local language model…'): llm=load_llm()
                except Exception: st.warning('LLM unavailable; ML fallback.')
            r=scan(kind,value,ml,llm)
            if kind=='url':
                context=assess_url(value,r['ml_score'])
                r['classification']=context['classification']; r['explanation']=context['reason']; r['url_policy']=context
                r['indicators']=list(dict.fromkeys(r['indicators']+context['structural_flags']))
            st.divider()
            st.header('Analysis Result')
            with st.container(border=True): ui.verdict(r)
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

def user_guide():
    st.markdown('<div class="pg-kicker">Help &amp; documentation</div>',unsafe_allow_html=True)
    st.header('User Guide')
    st.write('Learn how to inspect suspicious messages and links, understand the findings, and explore the AI & Security experiments.')
    with st.container(border=True):
        st.subheader('1. Scan an email')
        st.write('Open Email Scanner, paste the message including headers if available, or upload an .eml file. Remove private details first. Choose Analyze. Language-model analysis is optional and is only available on supported hosts.')
    with st.container(border=True):
        st.subheader('2. Scan a URL')
        st.write('Open URL Scanner, paste the address as text, and choose Analyze. Do not open a suspicious link. PhishGuard inspects its structure without visiting the destination.')
    with st.container(border=True):
        st.subheader('3. Understand your result')
        st.success('Legitimate — fewer risk indicators were detected. This is not proof that the message is safe.')
        st.warning('Suspicious — verify the sender and destination independently before taking action.')
        st.error('Phishing — high-risk indicators were detected. Avoid interacting with the message and report it to your security team.')
        st.caption('Email triage uses 30% and 70% boundaries. URL triage also uses conservative reference-homepage and structural context; URL text alone cannot confirm phishing.')
    with st.container(border=True):
        st.subheader('4. Explore the evidence')
        st.write('Review sender details, reported SPF/DKIM/DMARC checks, URL indicators and optional SHAP explanations. Authentication claims in pasted headers are not independently verified. Download the technical report only if you need it; keep it private.')
    with st.container(border=True):
        st.subheader('5. Explore the course experiments')
        st.write('Model Performance shows held-out benchmark metrics. Adversarial Lab runs controlled defensive test cases. Threat Intelligence compares a URL with an optional trusted domain list and reads registration age from an optional RDAP JSON record; it does not query a live reputation service.')
    st.subheader('Frequently asked questions')
    with st.expander('Why is the LLM option unavailable?'):
        st.write('The current hosting environment may not have the memory or dependencies required for live language-model inference. The trained ML scanner remains usable.')
    with st.expander('What if the result is incorrect?'):
        st.write('Phishing detection can produce false positives and false negatives. Verify through an independent trusted channel and never treat a low-risk result as a guarantee.')
    with st.expander('Can I enter confidential email content?'):
        st.write('No. This is a publicly hosted course application. Redact personal information, credentials and confidential material before submitting.')

# Use real Streamlit page links in two separately aligned groups.
pages = [
    st.Page(email_scanner,title='Email Scanner',default=True),
    st.Page(url_scanner,title='URL Scanner',url_path='url'),
    st.Page(performance,title='Model Performance',url_path='performance'),
    st.Page(adversarial,title='Adversarial Lab',url_path='lab'),
    st.Page(intelligence,title='Threat Intelligence',url_path='intelligence'),
    st.Page(user_guide,title='User Guide',url_path='guide'),
    st.Page(overview,title='Overview',url_path='overview'),
]
navigation = st.navigation(pages,position='hidden')
st.markdown("""
<style>
/* Hide platform chrome; Cloud-injected controls may vary by release. */
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stDeployButton"], [data-testid="stStatusWidget"], #MainMenu,
[data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapseButton"],
[data-testid="stAppViewBlockContainer"] > footer, footer {display:none !important;}
[data-testid="stMainBlockContainer"] {padding-top:1.4rem;}
.st-key-phishnav [data-testid="stPageLink"] a {padding:.45rem .65rem;border-radius:0;text-decoration:none;background:transparent;white-space:nowrap;}
.st-key-phishnav [data-testid="stPageLink"] a[aria-current="page"] {border-bottom:2px solid #38BDF8;color:#38BDF8;}
.st-key-phishnav [data-testid="stHorizontalBlock"] {flex-wrap:wrap;align-items:center;}
.st-key-phishnav [data-testid="stColumn"] {min-width:fit-content;}

[data-testid="stMainBlockContainer"], .block-container {max-width:1440px;padding:1.5rem clamp(1rem,4vw,3.5rem) 2rem;}
.stApp {background:radial-gradient(ellipse at 0% 0%,rgba(36,99,160,.10),transparent 38%),#0e1726;}
[data-testid="stHeading"] h1 {font-size:clamp(2.25rem,4vw,3.2rem);letter-spacing:-.045em;line-height:1.12;}
[data-testid="stHeading"] h2 {font-size:clamp(1.8rem,3vw,2.5rem);letter-spacing:-.035em;line-height:1.18;}
[data-testid="stHeading"] h3 {font-size:1.35rem;letter-spacing:-.02em;}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stLayoutWrapper"] > [data-testid="stVerticalBlock"][data-border="true"] {border-radius:14px;}
[data-testid="stMetric"] {background:#152235;border:1px solid #293b51;border-radius:12px;padding:1rem 1.1rem;}
[data-testid="stMetricValue"] {font-weight:700;letter-spacing:-.03em;}
[data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input {font-size:1rem;}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button {border-radius:9px;font-weight:650;min-height:2.7rem;}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #3d5069;border-radius:10px;}
[data-testid="stAlert"] {border-radius:10px;}
.st-key-phishnav {border-bottom:1px solid #304057;padding-bottom:.35rem;}
.st-key-phishnav [data-testid="stPageLink"] a {font-size:.95rem;padding:.6rem .55rem;}
.st-key-phishnav [data-testid="stPageLink"] a:hover {color:#7dd3fc;background:#16263a;}
.st-key-phishnav [data-testid="stPageLink"] a[aria-current="page"],.st-key-phishnav [data-testid="stPageLink"] a:has([data-testid="stMarkdownContainer"] strong) {border-bottom:2px solid #38bdf8;color:#7dd3fc;}
.pg-brand {font-size:clamp(2rem,4vw,3rem);font-weight:800;letter-spacing:-.045em;line-height:1.1;margin:0;}
.pg-brand-sub {color:#a9b8cb;font-size:.92rem;margin:.45rem 0 .5rem;}
.pg-kicker {color:#7dd3fc;font-size:.77rem;font-weight:650;letter-spacing:.11em;text-transform:uppercase;margin:0 0 .35rem;}
.pg-status {color:#86d9bd;font-size:.82rem;}
@media(max-width:760px){.st-key-phishnav [data-testid="stColumn"] {min-width:0!important;width:100%!important;flex:1 1 100%!important;} .st-key-phishnav [data-testid="stPageLink"] a {white-space:normal;font-size:.87rem;} [data-testid="stMainBlockContainer"] {padding-top:1rem;}}
</style>
""",unsafe_allow_html=True)
st.markdown('<div class="pg-brand">🛡️ PhishGuard</div><div class="pg-brand-sub">AI &amp; Security · Email and URL threat detection</div>',unsafe_allow_html=True)
with st.container(key='phishnav'):
    left,right=st.columns([5,2],vertical_alignment='center')
    with left:
        with st.container(horizontal=True,gap='small'):
            for page in pages[:5]: st.page_link(page,label=page.title)
    with right:
        with st.container(horizontal=True,horizontal_alignment='right',gap='small'):
            for page in pages[5:]: st.page_link(page,label=page.title)
if active_ml is None:
    st.warning('Validated model bundle is not available yet. Scanning is temporarily disabled; forensic analysis remains available.')
elif training and training.get('demo'):
    st.warning('Local synthetic demo models — not validated on real-world threats.')
else:
    st.markdown('<div class="pg-status">● &nbsp; Models trained on public phishing benchmarks</div>',unsafe_allow_html=True)
navigation.run()
st.divider()
st.caption('PhishGuard · AI & Security | Advisory classifications, not a security guarantee.')
