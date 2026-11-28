import pytest
from src.url_policy import assess_url
@pytest.mark.parametrize('host',['www.google.com','www.microsoft.com','www.apple.com','github.com','www.wikipedia.org','www.utdallas.edu','www.utexas.edu','example.org'])
def test_reference_homepage_high_model_score(host):
    r=assess_url('https://'+host+'/',.99)
    assert r['classification']=='Legitimate' and r['reference_match'] and r['ml_score']==.99
@pytest.mark.parametrize('url',['https://www.google.com.example.invalid/','https://www.google.com@example.invalid/','https://www.google.com/login','https://www.google.com/?q=test','https://www.google.com:8443/','http://www.google.com/','https://www.google.com/#test','https://www.google.com@www.google.com/','https://xn--bcher-kva.example/','http://192.0.2.1/','https://bit.ly/'])
def test_no_brand_bypass(url):
    r=assess_url(url,.99)
    assert not r['reference_match'] and r['classification']=='Suspicious'
@pytest.mark.parametrize('url',['','https://','file:///etc/passwd','https://a b','https://www.google.com:bad/'])
def test_invalid(url):
    with pytest.raises(ValueError): assess_url(url,.9)
def test_structural_warning_even_when_ml_low():
    assert assess_url('https://example.org@example.invalid/',.01)['classification']=='Suspicious'
