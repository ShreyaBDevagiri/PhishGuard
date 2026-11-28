"""Conservative URL triage. Reference origins are curated, not a live reputation feed."""
from urllib.parse import urlsplit
from src.forensics import url_evidence
REFERENCE_HOME_HOSTS=frozenset({'google.com','www.google.com','microsoft.com','www.microsoft.com','apple.com','www.apple.com','github.com','www.github.com','wikipedia.org','www.wikipedia.org','utexas.edu','www.utexas.edu','utdallas.edu','www.utdallas.edu','example.org','example.com','example.net'})
def assess_url(url,raw_score):
    evidence=url_evidence(url); f=evidence['features']
    p=urlsplit(url.strip() if '://' in url else 'https://'+url.strip())
    # Reject ambiguous ports rather than interpreting them as trusted origins.
    port=p.port
    clean=(p.scheme=='https' and port in (None,443) and not any(f[k] for k in ('userinfo','ip','punycode','shortener','percent')) and not evidence['mixed_script'] and not p.query and not p.fragment and not p.username and not p.password and p.netloc.isascii())
    exact_reference=clean and p.hostname in REFERENCE_HOME_HOSTS and p.path in ('','/')
    structural=[label for key,label in [('userinfo','User information in URL'),('ip','IP address hostname'),('punycode','Punycode hostname'),('shortener','Shortened URL'),('http','Unencrypted HTTP')] if f[key]]
    if evidence['mixed_script']: structural.append('Mixed writing systems')
    if exact_reference:
        return {'classification':'Legitimate','reason':'Exact HTTPS homepage on the curated reference list; no live reputation or content verification was performed.','reference_match':True,'structural_flags':structural,'ml_score':raw_score,'policy':'Reference homepage context'}
    if structural or raw_score>=.3:
        return {'classification':'Suspicious','reason':'Structural or model warning signs warrant independent verification. URL text alone cannot establish maliciousness.','reference_match':False,'structural_flags':structural,'ml_score':raw_score,'policy':'Conservative review'}
    return {'classification':'Legitimate','reason':'Few model or structural warning signs; this does not establish safety.','reference_match':False,'structural_flags':structural,'ml_score':raw_score,'policy':'Low model risk'}
