"""Passive security indicators, never fetch submitted sites."""
import re, unicodedata, ipaddress
from urllib.parse import urlsplit
from email import policy
from email.parser import Parser
from email.utils import parseaddr
from datetime import datetime,timezone

def host(url):
    return (urlsplit(url if '://' in url else 'https://'+url).hostname or '').rstrip('.').lower()

def url_evidence(url):
    from src.features import url_features
    f=url_features(url); h=host(url)
    try: unicode_host=h.encode('ascii').decode('idna')
    except (UnicodeError,ValueError): unicode_host=h
    scripts=set()
    for c in unicode_host:
        if c.isalpha():
            n=unicodedata.name(c,'')
            for script in ('LATIN','CYRILLIC','GREEK','HEBREW','ARABIC','HIRAGANA','KATAKANA','HANGUL','CJK'):
                if script in n: scripts.add(script); break
    return {'hostname':h,'unicode_hostname':unicode_host,'mixed_script':len(scripts)>1,'scripts':sorted(scripts),'features':f,'warning':'Lexical indicators are not proof of maliciousness.'}

def email_evidence(raw):
    from src.features import parse_email,safe_header
    parse_email(raw)
    m=Parser(policy=policy.default).parsestr(raw)
    def domain(field):
        try: a=parseaddr(safe_header(m,field))[1]
        except Exception: a=''
        return a.rsplit('@',1)[-1].lower() if '@' in a else None
    auth='; '.join(str(x) for x in m.get_all('Authentication-Results',[]))
    checks={k:re.findall(r'\b'+k+r'\s*=\s*([a-z]+)',auth,re.I) for k in ('spf','dkim','dmarc')}
    sender,reply,ret=(domain(x) for x in ('From','Reply-To','Return-Path'))
    return {'from_domain':sender,'reply_to_domain':reply,'return_path_domain':ret,'reply_domain_mismatch':bool(sender and reply and sender!=reply),'return_path_mismatch':bool(sender and ret and sender!=ret),'received_hops':len(m.get_all('Received',[])),'authentication_claims':checks,'auth_verified':False,'attachment_count':sum(p.get_content_disposition()=='attachment' for p in m.walk()),'warning':'Pasted authentication headers may be forged; only a trusted receiving MTA can establish SPF/DKIM/DMARC results. Missing is unknown, not failure.'}

def rdap_evidence(record,now=None):
    now=now or datetime.now(timezone.utc)
    dates=[]
    for event in record.get('events',[]):
        if event.get('eventAction')=='registration':
            try:
                dt=datetime.fromisoformat(event['eventDate'].replace('Z','+00:00'))
                if dt.tzinfo is not None and dt<=now: dates.append(dt)
            except (KeyError,ValueError,TypeError): pass
    days=(now-min(dates)).days if dates else None
    return {'domain':record.get('ldhName'),'age_days':days,'registered_within_30_days':None if days is None else days<30,'source':'Supplied RDAP record; provenance not authenticated'}

def intel_match(url,entries):
    h=host(url)
    domains={x.strip().lower().rstrip('.') for x in entries if isinstance(x,str) and x.strip() and not x.startswith('#')}
    return {'exact_domain_match':h in domains,'listed_parent_domain':any(h.endswith('.'+d) for d in domains),'source':'User-provided offline domain list','warning':'No match does not mean safe.'}
