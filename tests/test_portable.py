import numpy as np
import pytest
from src.portable import matrix,feature_names,PortableDetector,N_HASH

def bundle():
    return {'schema':1,'demo':False,'models':{k:{'features':list(feature_names(k)),'weights':[0.]*(len(feature_names(k))+(N_HASH if k=='email' else 0)),'intercept':0.} for k in ('url','email')}}

def test_portable_shapes():
    assert matrix('url',['https://example.org/']).shape==(1,len(feature_names('url')))
    assert matrix('email',['Course meeting']).shape==(1,len(feature_names('email'))+N_HASH)

def test_portable_score():
    ml=PortableDetector(bundle())
    assert ml.score('email','Course meeting')==.5
    assert ml.score('url','https://example.org/')==.5

def test_reject_synthetic():
    b=bundle();b['demo']=True
    with pytest.raises(ValueError): PortableDetector(b)

def test_reject_invalid_weights():
    b=bundle();b['models']['url']['weights'][0]=float('nan')
    with pytest.raises(ValueError): PortableDetector(b)
