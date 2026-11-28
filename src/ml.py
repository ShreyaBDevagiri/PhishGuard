from pathlib import Path
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from src.features import email_features,url_features

def email_text(rows): return [r['text'] for r in rows]
def email_numeric(rows): return [{k:v for k,v in r.items() if k!='text'} for r in rows]
def make_model(kind,algorithm='logistic'):
    if kind=='url': prep=DictVectorizer()
    else: prep=FeatureUnion([('text',make_pipeline(FunctionTransformer(email_text,validate=False),TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,max_features=30000))),('numeric',make_pipeline(FunctionTransformer(email_numeric,validate=False),DictVectorizer()))])
    if algorithm=='forest': clf=RandomForestClassifier(n_estimators=150,class_weight='balanced',random_state=42,n_jobs=2)
    elif algorithm=='xgboost':
        from xgboost import XGBClassifier
        clf=XGBClassifier(n_estimators=100,max_depth=4,n_jobs=2,random_state=42,eval_metric='logloss')
    else: clf=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)
    return make_pipeline(prep,clf)

def features(kind,inputs): return [(url_features if kind=='url' else email_features)(x) for x in inputs]

class MLDetector:
    def __init__(self,root='models'):
        self.models={k:joblib.load(Path(root)/f'{k}.joblib') for k in ('email','url')}
    def score(self,kind,value):
        model=self.models[kind]; return float(model.predict_proba(features(kind,[value]))[0,list(model.classes_).index(1)])
