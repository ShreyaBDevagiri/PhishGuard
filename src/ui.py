"""Readable presentation of security evidence; keep original structured data for export."""
import pandas as pd
import streamlit as st

def label(key):
    names={'ip':'IP address used as hostname','at':'At-sign count','http':'Unencrypted HTTP','punycode':'Punycode hostname','userinfo':'Credentials or user information in URL','terms':'Security-related terms','digits':'Digits in hostname','dots':'Dots in hostname','percent':'Percent-encoding symbols','shortener':'Known URL shortener','reply_mismatch':'Sender and reply-to differ','mixed_script':'Mixed writing systems','auth_verified':'Authentication independently verified','age_days':'Domain age (days)','registered_within_30_days':'Registered within 30 days','exact_domain_match':'Exact reputation-list match','listed_parent_domain':'Parent domain on reputation list','risk_score':'Risk score','base_score':'Original risk','canary_score':'Risk with test instruction','expected_label':'Expected class','classification_changed':'Classification changed','base_llm_available':'Original LLM response available','canary_llm_available':'Test LLM response available','received_hops':'Received header count','attachment_count':'Attachment count','sha256':'Dataset fingerprint'}
    return names.get(key,key.replace('_',' ').capitalize())

def value(v):
    if v is None: return 'Not available'
    if isinstance(v,bool): return 'Yes' if v else 'No'
    if isinstance(v,list): return ', '.join(str(x) for x in v) if v else 'None reported'
    if isinstance(v,float): return f'{v:.4f}'
    return str(v)

def fields(data,skip=()):
    rows=[{'Indicator':label(k),'Finding':value(v)} for k,v in data.items() if k not in skip and not isinstance(v,dict)]
    if rows: st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    for k,v in data.items():
        if k not in skip and isinstance(v,dict):
            st.markdown('**'+label(k)+'**'); fields(v)

def evidence(data):
    if 'hostname' in data:
        st.markdown('**Domain:**'); st.code(data['hostname'],language=None)
        if data.get('mixed_script'): st.warning('The domain mixes writing systems. This can indicate look-alike characters, but does not prove phishing.')
        st.markdown('**Domain characteristics**')
        fields({k:v for k,v in data.items() if k not in ('hostname','features','warning')})
        with st.expander('URL technical indicators'): fields(data.get('features',{}))
    elif 'authentication_claims' in data:
        c1,c2,c3=st.columns(3)
        c1.metric('Mail routing hops',data.get('received_hops',0))
        c2.metric('Attachments',data.get('attachment_count',0))
        c3.metric('Reply-to mismatch','Yes' if data.get('reply_domain_mismatch') else 'No')
        fields(data,skip=('authentication_claims','warning','received_hops','attachment_count','reply_domain_mismatch'))
        st.markdown('**Reported email authentication**')
        st.dataframe(pd.DataFrame([{'Check':k.upper(),'Reported result':', '.join(v) if v else 'Not reported'} for k,v in data['authentication_claims'].items()]),hide_index=True,use_container_width=True)
    else: fields(data,skip=('warning',))
    if data.get('warning'): st.caption(data['warning'])

def verdict(result):
    name=result['classification']; score=result['risk_score']
    message={'Legitimate':'Low-risk indicators detected','Suspicious':'Review this message or URL carefully','Phishing':'High-risk indicators detected'}.get(name,'Analysis complete')
    if name=='Phishing': st.error(name+' — '+message)
    elif name=='Suspicious': st.warning(name+' — '+message)
    else: st.success(name+' — '+message)
    a,b,c=st.columns(3)
    a.metric('Raw model risk' if 'url_policy' in result else 'Estimated risk',f'{score:.1%}')
    b.metric('Homepage reference','Matched' if result['url_policy']['reference_match'] else 'No match') if 'url_policy' in result else b.metric('ML score',f"{result['ml_score']:.1%}")
    c.metric('LLM score','Not used' if result['llm_score'] is None else f"{result['llm_score']:.1%}")
    if 'url_policy' not in result: st.progress(float(score))
    else: st.caption('The raw ML score is preserved for transparency. URL verdict uses a separate conservative triage policy, not a recalibrated probability.')
    st.caption('Analysis mode: '+(result['url_policy']['policy'] if 'url_policy' in result else result['mode'])+' · Results are advisory, not safety guarantees.')
    st.markdown('**Why this result?**')
    st.write(result['explanation'])
    indicators=result.get('indicators',[])
    if indicators:
        st.markdown('**Observed warning signs**')
        for item in indicators: st.write('• '+str(item))
    else: st.caption('No additional warning signs were reported by the active indicator checks.')
    for warning in result.get('warnings',[]): st.caption(warning)
    if result.get('links'):
        with st.expander('Analyzed links'):
            st.dataframe(pd.DataFrame([{'URL (text only)':r['url'],'ML risk':f"{r['score']:.1%}"} for r in result['links']]),hide_index=True,use_container_width=True)

def robustness_table(report):
    cases=report.get('cases',[])
    if cases:
        a,b,c=st.columns(3)
        a.metric('Test cases',len(cases))
        b.metric('Verdict changes',sum(bool(r.get('classification_changed')) for r in cases))
        c.metric('LLM tested','Yes' if report.get('llm_enabled') else 'No')
        rows=[]
        for r in cases:
            row={}
            for k,v in r.items():
                row[label(k)]=('Phishing' if v==1 else 'Legitimate') if k=='expected_label' else f'{v:.1%}' if k in ('base_score','canary_score') else value(v)
            rows.append(row)
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.caption('Verdict changes show sensitivity to the test instruction; they are not proof of attack success or resistance.')
    if report.get('external_corpus'):
        st.markdown('**External benchmark**'); fields(report['external_corpus'])
    if report.get('fixture_type'): st.caption(report['fixture_type'])
