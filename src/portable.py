"""Compact numerical model for the public demo, with no pickle or stored text vocabulary."""
import json
import math
from urllib.request import urlopen
import numpy as np
from scipy.sparse import csr_matrix,hstack
from scipy.special import expit,logit
from sklearn.feature_extraction.text import HashingVectorizer
from src.features import email_features,url_features

N_HASH=16384
URL_FEATURES=tuple(sorted(url_features('https://example.org/')))
EMAIL_FEATURES=('credentials','finance','length','links','reply_mismatch','urgency')
BUNDLE_URL='https://raw.githubusercontent.com/ShreyaBDevagiri/PhishGuard/deployment-models/model.json'
MAX_BYTES=3000000

def feature_names(kind):
    return URL_FEATURES if kind=='url' else EMAIL_FEATURES

def numeric(rows,names):
    return np.log1p(np.asarray([[r[n] for n in names] for r in rows],dtype=float))

def matrix(kind,texts):
    rows=[(url_features if kind=='url' else email_features)(t) for t in texts]
    nums=csr_matrix(numeric(rows,feature_names(kind)))
    if kind=='url': return nums
    vectorizer=HashingVectorizer(n_features=N_HASH,ngram_range=(1,2),alternate_sign=False,norm='l2')
    hashed=vectorizer.transform([r['text'] for r in rows])
    return hstack([nums,hashed],format='csr')

def calibrate(scores,model):
    c=model.get('calibration')
    if not c: return scores
    return expit(c['slope']*logit(np.clip(scores,1e-7,1-1e-7))+c['intercept'])

def probability(kind,model,values):
    return calibrate(expit(matrix(kind,values) @ np.asarray(model['weights'],dtype=float)+model['intercept']),model)

class PortableDetector:
    def __init__(self,bundle):
        if bundle.get('schema')!=1 or bundle.get('demo') is not False: raise ValueError('Expected real-data portable model v1')
        for kind in ('email','url'):
            model=bundle['models'][kind]
            expected=len(feature_names(kind))+(N_HASH if kind=='email' else 0)
            if model['features']!=list(feature_names(kind)) or len(model['weights'])!=expected: raise ValueError('Feature schema mismatch')
            if not np.isfinite(np.asarray(model['weights'],dtype=float)).all() or not math.isfinite(model['intercept']): raise ValueError('Nonfinite model')
            c=model.get('calibration')
            if c and (not math.isfinite(c['slope']) or c['slope']<=0 or not math.isfinite(c['intercept'])): raise ValueError('Invalid calibration')
        self.bundle=bundle
    @classmethod
    def download(cls):
        with urlopen(BUNDLE_URL,timeout=20) as response:
            data=response.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES: raise ValueError('Model bundle too large')
        return cls(json.loads(data))
    def score(self,kind,value):
        return float(probability(kind,self.bundle['models'][kind],[value])[0])
    def explain_url(self,url):
        import shap
        m=self.bundle['models']['url']; names=feature_names('url')
        ref=['https://example.org/','https://example.com/docs','https://example.net/about','http://192.0.2.1/','https://example.org/search?q=help']
        row=matrix('url',[url]).toarray()
        bg=matrix('url',ref).toarray()
        predict=lambda x:calibrate(expit(np.asarray(x) @ np.asarray(m['weights'])+m['intercept']),m)
        explainer=shap.Explainer(predict,bg,algorithm='permutation')
        values=explainer(row,max_evals=2*len(names)+1)
        result=[{'feature':n,'contribution':float(v)} for n,v in zip(names,values.values[0])]
        return {'baseline_probability':float(np.asarray(values.base_values).ravel()[0]),'attributions':sorted(result,key=lambda x:abs(x['contribution']),reverse=True),'note':'SHAP probability contribution relative to illustrative baseline; not causal evidence.'}
