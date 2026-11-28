from src.features import parse_email,url_features
import math
from src.llm import validate_output
import json

def checked_score(s):
    if isinstance(s,bool) or not isinstance(s,(int,float)) or not math.isfinite(s) or not 0<=s<=1: raise ValueError('Invalid detector score')
    return float(s)

def verdict(score,low=.3,high=.7):
    return 'Phishing' if score>=high else 'Suspicious' if score>=low else 'Legitimate'

def scan(kind,value,ml,llm=None,weight=.6,low=.3,high=.7):
    if not 0<=weight<=1 or not 0<=low<high<=1: raise ValueError('Invalid decision settings')
    if kind not in ('url','email'): raise ValueError('Unknown input type')
    scores=[]; indicators=[]; warnings=[]; explanation=None; llm_score=None
    if kind=='url': links=[value]; base=None
    else:
        text,links,_,_=parse_email(value); base=checked_score(ml.score('email',value))
    for link in links[:100]:
        try:
            f=url_features(link); s=checked_score(ml.score('url',link)); scores.append({'url':link,'score':s})
            for k,label in [('ip','IP address hostname'),('userinfo','URL contains user information'),('punycode','Punycode hostname'),('shortener','Shortened URL')]:
                if f[k]: indicators.append(label)
        except ValueError:
            if kind=='url': raise
            warnings.append('Skipped malformed link')
    if len(links)>100: warnings.append('Only first 100 links analyzed')
    ml_score=max([s['score'] for s in scores]+([] if base is None else [base]))
    if kind=='email':
        if llm is None: warnings.append('LLM disabled; ML-only result')
        else:
            try:
                result=validate_output(json.dumps(llm.analyze(text))); llm_score=result['risk_score']; indicators.extend(result['indicators']); explanation=result['explanation']
            except Exception: warnings.append('LLM unavailable or invalid response; ML-only result')
    score=ml_score if llm_score is None else weight*ml_score+(1-weight)*llm_score
    return {'classification':verdict(score,low,high),'risk_score':score,'ml_score':ml_score,'email_score':base,'llm_score':llm_score,'mode':'hybrid' if llm_score is not None else 'ML only','links':scores,'indicators':list(dict.fromkeys(indicators)),'explanation':explanation or 'Classification based on learned email/URL features; indicators are not proof of phishing.','warnings':warnings}
