"""Local, model-specific SHAP explanation of URL lexical features."""
import numpy as np
from src.features import url_features

def explain_url(ml,url):
    import shap
    model=ml.models['url']; vectorizer=model.steps[0][1]; classifier=model.steps[-1][1]
    row=vectorizer.transform([url_features(url)]).toarray()
    # Fixed inert reference URLs, not test observations. Attribution is relative to this baseline.
    reference=['https://example.org/','https://example.com/docs','https://www.example.net/about','http://192.0.2.1/','https://example.org/search?q=help']
    bg=vectorizer.transform([url_features(u) for u in reference]).toarray()
    index=list(classifier.classes_).index(1)
    explainer=shap.Explainer(lambda x:classifier.predict_proba(x)[:,index],bg,algorithm='permutation')
    values=explainer(row,max_evals=2*row.shape[1]+1)
    result=[{'feature':str(name),'contribution':float(v)} for name,v in zip(vectorizer.get_feature_names_out(),values.values[0])]
    return {'baseline_probability':float(np.asarray(values.base_values).ravel()[0]),'attributions':sorted(result,key=lambda x:abs(x['contribution']),reverse=True),'note':'Probability contribution relative to fixed illustrative baseline; not causal evidence.'}
