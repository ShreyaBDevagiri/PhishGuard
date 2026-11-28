import pytest
from src.features import url_features,parse_email,email_features
from src.hybrid import scan,verdict
from src.llm import validate_output
class ML:
    def score(self,k,v): return .8 if k=='url' else .6
class LLM:
    def analyze(self,t): return {'risk_score':.9,'indicators':['urgency'],'explanation':'Test'}
class Broken:
    def analyze(self,t): raise RuntimeError()
def test_url(): assert url_features('http://192.0.2.1/x')['ip']==1
@pytest.mark.parametrize('url',['','file:///etc/passwd','https://','https://a b'])
def test_bad_url(url):
    with pytest.raises(ValueError): url_features(url)
def test_email():
    t,l,_,_=parse_email('Subject: hello\n\nSee https://example.org.'); assert 'hello' in t and l==['https://example.org']
def test_html(): assert parse_email('Content-Type: text/html\n\n<a href="https://example.org">Link</a>')[1]==['https://example.org']
def test_hybrid(): assert scan('email','hello https://example.org',ML(),LLM())['risk_score']==pytest.approx(.84)
def test_fallback(): assert scan('email','hello',ML(),Broken())['mode']=='ML only'
def test_url_only(): assert scan('url','https://example.org',ML(),LLM())['llm_score'] is None
@pytest.mark.parametrize('s,v',[(0,'Legitimate'),(.3,'Suspicious'),(.7,'Phishing')])
def test_threshold(s,v): assert verdict(s)==v
def test_json(): assert validate_output('{"risk_score":0.5,"indicators":[],"explanation":"test"}')['risk_score']==.5
@pytest.mark.parametrize('score',['NaN','true','2'])
def test_bad_json(score):
    with pytest.raises(ValueError): validate_output('{"risk_score":'+score+',"indicators":[],"explanation":"test"}')
