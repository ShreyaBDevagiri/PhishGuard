"""Train and evaluate public deployment model, export only numeric coefficients and aggregate metrics."""
import argparse,json,os
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src.portable import matrix,feature_names,PortableDetector,probability
from research import metrics,tune
from scipy.special import logit
from sklearn.metrics import brier_score_loss

def fit_calibration(y,s):
    x=logit(np.clip(s,1e-7,1-1e-7)).reshape(-1,1)
    clf=LogisticRegression(C=1.0,max_iter=1000).fit(x,y)
    slope=float(clf.coef_[0,0]); intercept=float(clf.intercept_[0])
    return {'slope':slope,'intercept':intercept} if slope>0 else {'slope':1.,'intercept':0.}

def split(df):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=42).split(df,groups=df.group))
    tr,rest=df.iloc[a],df.iloc[b]
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=42).split(rest,groups=rest.group))
    va,te=rest.iloc[a],rest.iloc[b]
    if any(set(d.label)!={0,1} for d in (tr,va,te)): raise ValueError('Both labels required in all splits')
    assert not (set(tr.group)&set(va.group) or set(tr.group)&set(te.group) or set(va.group)&set(te.group))
    return tr,va,te

def build(root):
    manifest=json.loads((root/'manifest.json').read_text())
    result={'schema':1,'demo':False,'created_utc':datetime.now(timezone.utc).isoformat(),'source_commit':os.environ.get('GITHUB_SHA','local'),'manifest':manifest,'models':{},'report':{'demo':False,'model_family':'Deployment logistic regression; hashed email n-grams and lexical URL features','llm_model':None}}
    for kind in ('email','url'):
        df=pd.read_csv(root/f'{kind}.csv').dropna(subset=['text','label','group'])
        df['text']=df.text.astype(str)
        tr,va,te=split(df)
        X=matrix(kind,tr.text); scaler=StandardScaler(with_mean=False); Xs=scaler.fit_transform(X)
        clf=LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42).fit(Xs,tr.label)
        model={'features':list(feature_names(kind)),'weights':(clf.coef_[0]/scaler.scale_).tolist(),'intercept':float(clf.intercept_[0]),'train_n':len(tr)}
        vs=probability(kind,model,va.text); ts=probability(kind,model,te.text)
        np.testing.assert_allclose(ts,clf.predict_proba(scaler.transform(matrix(kind,te.text)))[:,1],rtol=1e-6,atol=1e-8)
        raw_brier=float(brier_score_loss(te.label,ts))
        model['calibration']=fit_calibration(va.label,vs)
        vs=probability(kind,model,va.text); ts=probability(kind,model,te.text)
        _,threshold=tune(va.label.to_numpy(),vs)
        model['binary_threshold']=threshold
        result['models'][kind]=model
        result['report'][kind]={'ml':metrics(te.label,ts,threshold),'validation_n':len(va),'test_n':len(te),'llm_test_coverage':0.0}
        result['report'][kind]['calibration']={'method':'Validation-only Platt scaling','raw_test_brier':raw_brier,'calibrated_test_brier':float(brier_score_loss(te.label,ts))}
    detector=PortableDetector(result)
    assert 0<=detector.score('url','https://example.org/')<=1
    assert 0<=detector.score('email','Subject: Project meeting\n\nCourse schedule')<=1
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/real'); p.add_argument('--out',default='deployment/model.json'); a=p.parse_args()
    result=build(Path(a.data)); target=Path(a.out); target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,allow_nan=False,separators=(',',':')))
    print(json.dumps(result['report'],indent=2))
