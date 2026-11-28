import re, ipaddress
from urllib.parse import urlsplit
from email import policy
from email.parser import Parser
from html.parser import HTMLParser

URL_RE = re.compile(r'https?://[^\s<>"\']+', re.I)

def url_features(url):
    if not isinstance(url, str) or not url.strip() or len(url)>8192:
        raise ValueError('Invalid URL length')
    url=url.strip()
    if any(c.isspace() or ord(c)<32 for c in url): raise ValueError('Whitespace in URL')
    p=urlsplit(url if '://' in url else 'https://'+url)
    h=p.hostname
    if p.scheme not in ('http','https') or not h: raise ValueError('Expected HTTP(S) URL')
    try: ipaddress.ip_address(h); ip=1
    except ValueError: ip=0
    return dict(length=len(url), host_length=len(h), path_length=len(p.path), dots=h.count('.'), ip=ip, at=url.count('@'), hyphens=h.count('-'), percent=url.count('%'), digits=sum(c.isdigit() for c in h), query_length=len(p.query), http=int(p.scheme=='http'), punycode=int('xn--' in h), shortener=int(h in {'bit.ly','tinyurl.com','t.co'}), terms=sum(x in url.lower() for x in ('login','verify','secure','account','update','password')), userinfo=int(p.username is not None))

class HTMLText(HTMLParser):
    def __init__(self): super().__init__(); self.text=[]; self.links=[]
    def handle_data(self,data): self.text.append(data)
    def handle_starttag(self,tag,attrs):
        self.links.extend(v for k,v in attrs if k=='href' and v and v.startswith(('http://','https://')))

def safe_header(msg,name):
    try: return str(msg.get(name,''))
    except Exception:
        return next((str(v) for k,v in msg.raw_items() if k.lower()==name.lower()), '')

def parse_email(raw):
    if not raw.strip() or len(raw)>200000: raise ValueError('Email must contain 1–200000 characters')
    msg=Parser(policy=policy.default).parsestr(raw)
    body=[]; links=[]
    for part in msg.walk():
        if part.is_multipart() or part.get_content_disposition()=='attachment': continue
        if part.get_content_type() not in ('text/plain','text/html'): continue
        try: content=part.get_content(errors='replace')
        except Exception:
            content=part.get_payload()
            if not isinstance(content,str): continue
        if not isinstance(content,str): continue
        if part.get_content_type()=='text/html':
            parser=HTMLText(); parser.feed(content); body.extend(parser.text); links.extend(parser.links)
        else: body.append(content)
    text=safe_header(msg,'Subject')+'\n'+'\n'.join(body)
    if not text.strip(): text=raw
    links.extend(x.rstrip('.,);]') for x in URL_RE.findall(text))
    return text, list(dict.fromkeys(links)), safe_header(msg,'From'), safe_header(msg,'Reply-To')

def email_features(raw):
    text,links,sender,reply=parse_email(raw)
    low=text.lower()
    return {'text':text,'length':len(text),'links':len(links),'urgency':sum(x in low for x in ('urgent','immediately','suspend','deadline')),'credentials':sum(x in low for x in ('password','verify','credential','sign in')),'finance':sum(x in low for x in ('payment','invoice','wire','bank')),'reply_mismatch':int(bool(sender and reply and sender.lower()!=reply.lower()))}
