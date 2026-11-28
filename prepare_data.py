"""Download only from known corpus providers; never visit dataset URLs."""
import argparse,hashlib,json,re,unicodedata
from pathlib import Path
import pandas as pd
import tldextract
from src.features import url_features
from src.forensics import host
extract=tldextract.TLDExtract(suffix_list_urls=(),include_psl_private_domains=True)

def domain_group(url):
    h=host(url); p=extract(h)
    return p.top_domain_under_public_suffix or h

def email_group(text):
    # Heuristic template grouping; not a guaranteed campaign identifier.
    t=unicodedata.normalize('NFKC',text).lower()
    t=re.sub(r'https?://\S+|[\w.+-]+@[\w.-]+|\d+',' ',t)
    t=re.sub(r'\W+',' ',t).strip()
    return hashlib.sha256(t[:250].encode()).hexdigest()

def clean(df,kind,n):
    df=df.dropna(subset=['text','label']).copy()
    df['text']=df.text.astype(str).str.strip()
    df=df[df.text.str.len().between(1,200000 if kind=='email' else 8192)]
    df['label']=df.label.astype(int)
    if kind=='url':
        def valid(x):
            try: url_features(x); return True
            except (ValueError,UnicodeError): return False
        df=df[df.text.map(valid)]
    # Exclude exact duplicates with contradictory labels before sampling.
    conflict=df.groupby('text').label.nunique()
    df=df[~df.text.isin(conflict[conflict>1].index)].drop_duplicates('text')
    df['group']=df.text.map(domain_group if kind=='url' else email_group)
    if n:
        df=pd.concat([part.sample(min(n,len(part)),random_state=42) for _,part in df.groupby('label')])
    return df.sample(frac=1,random_state=42).reset_index(drop=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--per-class',type=int,default=2000); p.add_argument('--out',default='data/real'); p.add_argument('--email-csv'); p.add_argument('--url-csv'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.email_csv: email=pd.read_csv(a.email_csv); es='user-provided canonical CSV'
    else:
        from datasets import load_dataset
        dataset=load_dataset('zefang-liu/phishing-email-dataset',split='train')
        email=dataset.to_pandas().rename(columns={'Email Text':'text','Email Type':'label'})
        email['label']=email.label.map({'Safe Email':0,'Phishing Email':1}); es='zefang-liu/phishing-email-dataset (LGPL-3.0; original Kaggle corpus; noisy spam/phishing labels)'
    if a.url_csv: url=pd.read_csv(a.url_csv); us='user-provided canonical CSV'
    else:
        from ucimlrepo import fetch_ucirepo
        ds=fetch_ucirepo(id=967)
        url=pd.DataFrame({'text':ds.data.features['URL'],'label':1-ds.data.targets.iloc[:,0].astype(int)}); us='UCI PhiUSIIL #967 (CC BY 4.0), inverted labels'
    manifest={'seed':42,'per_class_limit':a.per_class,'sources':{}}
    for kind,df,source in [('email',email,es),('url',url,us)]:
        d=clean(df[['text','label']],kind,a.per_class)
        if set(d.label)!={0,1}: raise ValueError('Both classes required')
        path=out/f'{kind}.csv'; d.to_csv(path,index=False)
        manifest['sources'][kind]={'source':source,'counts':{str(k):int(v) for k,v in d.label.value_counts().items()},'groups':int(d.group.nunique()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2))
if __name__=='__main__': main()
