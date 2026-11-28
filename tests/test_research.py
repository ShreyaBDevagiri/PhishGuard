from datetime import datetime,timezone
import numpy as np
from src.forensics import url_evidence,email_evidence,rdap_evidence,intel_match
from research import metrics,tune
from robustness import assess
def test_unicode():
    assert url_evidence('https://exаmple.test')['mixed_script']
def test_auth_claims():
    r=email_evidence('From: a@example.org\nReply-To: b@example.net\nAuthentication-Results: mx.example.org; spf=pass; dkim=fail; dmarc=fail\n\nHello')
    assert r['reply_domain_mismatch'] and r['authentication_claims']['dkim']==['fail'] and not r['auth_verified']
def test_no_auth():
    assert email_evidence('Hello')['authentication_claims']['spf']==[]
def test_rdap():
    r=rdap_evidence({'events':[{'eventAction':'registration','eventDate':'2025-01-01T00:00:00Z'}]},datetime(2025,1,10,tzinfo=timezone.utc))
    assert r['age_days']==9 and r['registered_within_30_days']
def test_missing_rdap(): assert rdap_evidence({})['age_days'] is None
def test_intel():
    assert intel_match('https://a.example.test',['example.test'])['listed_parent_domain']
    assert not intel_match('https://notexample.test',['example.test'])['listed_parent_domain']
def test_metrics():
    r=metrics([0,0,1,1],[.1,.2,.8,.9],.5)
    assert r['f1']==1 and r['roc_auc']==1 and r['confusion_matrix']==[[2,0],[0,2]]
def test_tune():
    w,t=tune(np.array([0,1]),np.array([.1,.9]),np.array([.2,.8]))
    assert 0<=w<=1 and .1<t<=.9
def test_robustness():
    class ML:
        def score(self,k,v): return .5
    r=assess(ML())
    assert len(r['cases'])==4 and not r['llm_enabled']

def test_malformed_email_header_fallback():
    from src.features import safe_header
    class Malformed:
        def get(self,*args): raise AttributeError('malformed address')
        def raw_items(self): return [('From','invalid group:;')]
    assert safe_header(Malformed(),'From')=='invalid group:;'
def test_malformed_mime_charset():
    from src.features import parse_email
    assert 'Hello' in parse_email('Content-Type: text/plain; charset=not-a-real-charset\n\nHello')[0]
