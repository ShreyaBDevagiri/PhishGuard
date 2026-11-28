import json
import numpy as np
import pytest
from src.llm import validate_output
from src.hybrid import scan
from src.portable import calibrate
from publish_model import fit_calibration

@pytest.mark.parametrize('raw',['{"risk_score":0.5,"risk_score":0.9,"indicators":[],"explanation":"x"}','[]','{"risk_score":0.5,"indicators":[],"explanation":"x","extra":1}'])
def test_bad_schema(raw):
    with pytest.raises(ValueError): validate_output(raw)
class ML:
    def score(self,k,v): return .8
class Bad:
    def analyze(self,t): return {'risk_score':float('nan'),'indicators':[],'explanation':'x'}
def test_invalid_llm_falls_back():
    r=scan('email','Subject: Test\n\nMeeting notes.',ML(),Bad())
    assert r['mode']=='ML only' and r['risk_score']==.8
def test_calibration_monotonic():
    s=np.array([.1,.2,.4,.6,.8,.9])
    c=fit_calibration(np.array([0,0,0,1,1,1]),s)
    v=calibrate(s,{'calibration':c})
    assert np.all(np.diff(v)>0) and np.all((v>=0)&(v<=1))
def test_no_network_for_submitted_url(monkeypatch):
    import urllib.request
    def fail(*args,**kwargs): raise AssertionError('Network accessed')
    monkeypatch.setattr(urllib.request,'urlopen',fail)
    assert scan('url','https://example.org/',ML())['risk_score']==.8
