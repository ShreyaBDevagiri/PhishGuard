"""Evaluate an independently supplied, authorized labeled corpus; never publish raw messages."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd
from research import metrics
from src.hybrid import scan
from src.portable import PortableDetector
from src.llm import CompactLLMDetector
def evaluate(path,model,provenance,llm=None):
    path=Path(path); df=pd.read_csv(path)
    required={'text','label','origin'}
    if not required.issubset(df.columns): raise ValueError('Expected text,label,origin columns')
    if df[list(required)].isna().any().any() or not set(df.label).issubset({0,1}) or set(df.label)!={0,1}: raise ValueError('Invalid corpus labels or missing data')
    if df.text.duplicated().any(): raise ValueError('Duplicate messages')
    if not df.text.astype(str).str.len().between(1,200000).all(): raise ValueError('Invalid message length')
    out={'provenance':provenance,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'n':len(df),'origin_results':{},'note':'Independent provenance and train/test disjointness must be established by corpus provider. No raw messages included.'}
    rows=[scan('email',str(x),model,llm) for x in df.text]
    df=df.assign(ml=[r['ml_score'] for r in rows],hybrid=[r['risk_score'] for r in rows],valid=[r['llm_score'] is not None for r in rows])
    for name,d in [('all',df),*df.groupby('origin')]:
        if set(d.label)=={0,1}: out['origin_results'][str(name)]={'ml':metrics(d.label,d.ml,.5),'hybrid_fallback':metrics(d.label,d.hybrid,.5),'llm_coverage':float(d.valid.mean())}
        else: out['origin_results'][str(name)]={'n':len(d),'note':'Both labels required for comparative metrics'}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corpus',required=True);p.add_argument('--model',required=True);p.add_argument('--provenance',required=True);p.add_argument('--llm',action='store_true');p.add_argument('--out',default='results/independent.json');a=p.parse_args()
    model=PortableDetector(json.loads(Path(a.model).read_text())); report=evaluate(a.corpus,model,a.provenance,CompactLLMDetector() if a.llm else None)
    target=Path(a.out);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(report,indent=2,allow_nan=False))
