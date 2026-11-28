import numpy as np
from research import fallback_comparison

def test_fallback_and_matched_subset():
    y=np.array([0,0,1,1])
    v=np.array([[.1,.2],[.2,np.nan],[.9,.8],[.8,.9]])
    result=fallback_comparison(y,y,v,v)
    assert result['hybrid_fallback']['n']==4
    assert result['hybrid_fallback']['accuracy']==1
    assert result['paired_valid']['LLM only']['n']==3
def test_all_llm_missing():
    y=np.array([0,1])
    v=np.array([[.1,np.nan],[.9,np.nan]])
    result=fallback_comparison(y,y,v,v)
    assert result['hybrid_fallback']['n']==2
    assert 'paired_valid' not in result
