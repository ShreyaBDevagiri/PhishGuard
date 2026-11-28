import argparse,json
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,f1_score
from src.ml import make_model,features

def train(kind,path,out,algorithms):
    df=pd.read_csv(path).dropna(subset=['text','label']); df['text']=df.text.astype(str)
    if not set(df.label.unique())=={0,1}: raise ValueError('Labels must be 0 and 1')
    conflicts=df.groupby('text').label.nunique(); df=df[~df.text.isin(conflicts[conflicts>1].index)].drop_duplicates('text'); df['label']=df.label.astype(int)
    if 'group' in df:
        from sklearn.model_selection import GroupShuffleSplit
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=42).split(df,groups=df.group)); tr=df.iloc[a]; rest=df.iloc[b]
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=42).split(rest,groups=rest.group)); va=rest.iloc[a]; te=rest.iloc[b]
    else:
        tr,rest=train_test_split(df,test_size=.3,stratify=df.label,random_state=42); va,te=train_test_split(rest,test_size=.5,stratify=rest.label,random_state=42)
    if any(set(part.label)!={0,1} for part in (tr,va,te)): raise ValueError('Each split must contain both classes')
    x,y=features(kind,tr.text),tr.label; xv=features(kind,va.text); xt=features(kind,te.text)
    candidates=[]
    for alg in algorithms:
        model=make_model(kind,alg); model.fit(x,y); candidates.append((f1_score(va.label,model.predict(xv),zero_division=0),alg,model))
    score,alg,model=max(candidates,key=lambda z:z[0]); out.mkdir(parents=True,exist_ok=True); joblib.dump(model,out/f'{kind}.joblib'); te.to_csv(out/f'{kind}_test.csv',index=False)
    va.to_csv(out/f'{kind}_validation.csv',index=False)
    return {'selected':alg,'validation_f1':{a:s for s,a,m in candidates},'test':classification_report(te.label,model.predict(xt),output_dict=True,zero_division=0),'sizes':[len(tr),len(va),len(te)],'grouped_split':'group' in df}
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--email',required=True); p.add_argument('--url',required=True); p.add_argument('--out',default='models'); p.add_argument('--algorithms',nargs='+',default=['logistic','forest']); p.add_argument('--demo',action='store_true',help='Mark synthetic data runs'); a=p.parse_args(); out=Path(a.out)
    results={k:train(k,getattr(a,k),out,a.algorithms) for k in ('email','url')}; results['demo']=a.demo; (out/'training_report.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2))
