import argparse,json,time
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix
from src.ml import MLDetector
from src.llm import LLMDetector
from src.hybrid import scan
p=argparse.ArgumentParser(); p.add_argument('--models',default='models'); p.add_argument('--llm',action='store_true'); a=p.parse_args(); root=Path(a.models); ml=MLDetector(root); llm=LLMDetector() if a.llm else None

def collect(df,kind):
    return [scan(kind,t,ml,llm) for t in df.text]
def score(y,values,threshold):
    pred=[int(v>=threshold) for v in values]; return {'metrics':classification_report(y,pred,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist()}
from sklearn.metrics import f1_score
out={'demo':json.loads((root/'training_report.json').read_text()).get('demo'),'binary_policy':'Validation-selected threshold; suspicious rate reported separately at fixed 0.3/0.7 boundaries'}
for kind in ('email','url'):
    va=pd.read_csv(root/f'{kind}_validation.csv'); te=pd.read_csv(root/f'{kind}_test.csv'); v=collect(va,kind); start=time.monotonic(); t=collect(te,kind); elapsed=time.monotonic()-start
    res={'mean_scan_seconds':elapsed/len(t),'llm_coverage':sum(r['llm_score'] is not None for r in t)/len(t)}
    for key in ('ml_score','llm_score','risk_score'):
        if key!='ml_score' and (kind=='url' or not a.llm): continue
        if any(r['llm_score'] is None for r in v+t) and key!='ml_score': continue
        threshold=max([i/20 for i in range(1,20)],key=lambda q:f1_score(va.label,[int(r[key]>=q) for r in v],zero_division=0))
        vals=[r[key] for r in t]; res[key]={'threshold':threshold,'suspicious_rate':sum(.3<=x<.7 for x in vals)/len(vals),**score(te.label,vals,threshold)}
    out[kind]=res
Path('results').mkdir(exist_ok=True); Path('results/evaluation.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
