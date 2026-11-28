"""Held-out comparison with validation-only fusion and aggregate-only reporting."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,roc_curve,average_precision_score,brier_score_loss,confusion_matrix)
from src.ml import MLDetector
from src.hybrid import scan

def metrics(y,s,threshold):
    y=np.asarray(y); s=np.asarray(s); pred=(s>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    fpr,tpr,_=roc_curve(y,s)
    return {'n':len(y),'threshold':threshold,'accuracy':accuracy_score(y,pred),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'false_positive_rate':float(fp/max(1,fp+tn)),'roc_auc':roc_auc_score(y,s),'average_precision':average_precision_score(y,s),'brier':brier_score_loss(y,s),'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]],'roc':{'fpr':fpr.tolist(),'tpr':tpr.tolist()},'suspicious_rate':float(np.mean((s>=.3)&(s<.7)))}

def tune(y,ml,llm=None):
    choices=[1.] if llm is None else [0.,.25,.5,.6,.75,1.]
    best=None
    for w in choices:
        scores=ml if llm is None else w*ml+(1-w)*llm
        for t in np.arange(.05,1,.05):
            f=f1_score(y,scores>=t,zero_division=0)
            candidate=(float(f),-abs(float(t)-.5),-abs(w-.6),float(w),float(t))
            if best is None or candidate>best: best=candidate
    return best[-2:]

def sample(df,limit):
    if not limit or len(df)<=limit:return df
    return pd.concat([x.sample(min(len(x),max(1,limit//2)),random_state=42) for _,x in df.groupby('label')]).sample(frac=1,random_state=42)

def collect(df,kind,ml,llm):
    rows=[]; start=time.monotonic()
    for x in df.text:
        r=scan(kind,x,ml,llm); rows.append([r['ml_score'],r['llm_score']])
    return np.asarray(rows,dtype=float), (time.monotonic()-start)/len(rows)

def fallback_comparison(yv,yt,v,t):
    # Evaluate the deployed decision policy on every held-out email.
    # Missing LLM scores use ML only, never fabricated language-model outputs.
    vs=np.where(np.isfinite(v[:,1]),.6*v[:,0]+.4*v[:,1],v[:,0])
    ts=np.where(np.isfinite(t[:,1]),.6*t[:,0]+.4*t[:,1],t[:,0])
    _,threshold=tune(yv,vs)
    result={'hybrid_fallback':metrics(yt,ts,threshold)}
    result['hybrid_fallback']['ml_weight_when_llm_available']=.6
    vm=np.isfinite(v[:,1]); tm=np.isfinite(t[:,1])
    if set(yv[vm])=={0,1} and set(yt[tm])=={0,1}:
        _,mt=tune(yv[vm],v[vm,0]); _,lt=tune(yv[vm],v[vm,1])
        w,ht=tune(yv[vm],v[vm,0],v[vm,1])
        result['paired_valid']={'ML only':metrics(yt[tm],t[tm,0],mt),'LLM only':metrics(yt[tm],t[tm,1],lt),'Hybrid':metrics(yt[tm],w*t[tm,0]+(1-w)*t[tm,1],ht)}
    return result

def experiment(root,model=None,limit=0):
    root=Path(root); ml=MLDetector(root)
    from src.llm import LLMDetector
    llm=LLMDetector(model) if model else None
    report={'demo':json.loads((root/'training_report.json').read_text())['demo'],'llm_model':model,'policy':'Validation-only weight and threshold search; identical held-out records for all models. LLM failures reported, no fabricated scores.'}
    for kind in ('url','email'):
        val=pd.read_csv(root/f'{kind}_validation.csv'); test=pd.read_csv(root/f'{kind}_test.csv')
        if kind=='email' and llm: val=sample(val,limit); test=sample(test,limit)
        if any(set(d.label)!={0,1} for d in (val,test)): raise ValueError('Evaluation needs both labels in each split')
        if 'group' in val and set(val.group)&set(test.group): raise ValueError('Group leakage')
        v,vt=collect(val,kind,ml,llm if kind=='email' else None); t,tt=collect(test,kind,ml,llm if kind=='email' else None)
        yv=val.label.to_numpy(); yt=test.label.to_numpy()
        _,threshold=tune(yv,v[:,0])
        result={'ml':metrics(yt,t[:,0],threshold),'validation_n':len(val),'test_n':len(test),'seconds_per_scan':tt,'llm_test_coverage':float(np.isfinite(t[:,1]).mean()),'llm_validation_coverage':float(np.isfinite(v[:,1]).mean())}
        if kind=='email' and llm:
            result.update(fallback_comparison(yv,yt,v,t))
            if np.isfinite(v[:,1]).all() and np.isfinite(t[:,1]).all():
                _,lt=tune(yv,v[:,1]); w,ht=tune(yv,v[:,0],v[:,1])
                result['llm']=metrics(yt,t[:,1],lt); result['hybrid']=metrics(yt,w*t[:,0]+(1-w)*t[:,1],ht); result['hybrid']['ml_weight']=w
            else: result['comparison_status']='Incomplete LLM coverage: full-coverage LLM-only comparison withheld. Hybrid with ML fallback is evaluated on all test emails; valid-response comparisons use a labeled subset.'
        report[kind]=result
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--models',default='models'); p.add_argument('--llm-model'); p.add_argument('--llm-limit',type=int,default=0); p.add_argument('--out',default='results/research.json'); a=p.parse_args()
    report=experiment(a.models,a.llm_model,a.llm_limit)
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2)); print(json.dumps({k:{n:r.get('f1') for n,r in report[k].items() if isinstance(r,dict) and 'f1' in r} for k in ('url','email')},indent=2))
