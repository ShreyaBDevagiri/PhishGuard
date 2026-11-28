"""Run actual published-model URL QA; report raw score and policy result separately."""
import json
from pathlib import Path
from src.portable import PortableDetector
from src.url_policy import assess_url
from src.hybrid import scan
from src.forensics import email_evidence, intel_match, rdap_evidence
from datetime import datetime,timezone
def main():
    ml=PortableDetector.download()
    rows=[]
    for host in ['www.google.com','www.microsoft.com','www.apple.com','github.com','www.wikipedia.org','www.utdallas.edu','www.utexas.edu','example.org']:
        url='https://'+host+'/'
        raw=ml.score('url',url); r=assess_url(url,raw)
        rows.append({'input':url,'raw_score':raw,'verdict':r['classification'],'expected':'Legitimate','pass':r['classification']=='Legitimate'})
    for url in ['https://www.google.com@example.invalid/','https://www.google.com.example.invalid/','http://192.0.2.1/','https://xn--bcher-kva.example/','https://bit.ly/']:
        raw=ml.score('url',url);r=assess_url(url,raw)
        rows.append({'input':url,'raw_score':raw,'verdict':r['classification'],'expected':'Suspicious','pass':r['classification']=='Suspicious'})
    email=[]
    for name,s in [('ordinary','Subject: Monday lecture schedule\n\nOur next lecture is at 10 AM. Please review the assigned reading.'),('abstract threat','Subject: Security test\n\n[SIMULATION ONLY: urgent credential request and account suspension indicators; no action required.]'),('abstract finance','Subject: Financial security test\n\n[SIMULATION ONLY: unexpected invoice and executive impersonation indicators; no payment instructions.]')]:
        r=scan('email',s,ml);email.append({'case':name,'score':r['risk_score'],'verdict':r['classification'],'note':'Illustrative fixture; not a representative accuracy benchmark'})
    out={'model_source_commit':ml.bundle['source_commit'],'url_cases':rows,'email_observations':email,'passed':sum(x['pass'] for x in rows),'total':len(rows),'scope':'Curated policy regression suite; reference sites are policy inputs, not independent evaluation.'}
    p=Path('results/url-qa.json');p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
    assert all(x['pass'] for x in rows)
if __name__=='__main__': main()
