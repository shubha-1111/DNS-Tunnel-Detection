import joblib
import json
import pandas as pd
from core.features import extract_features

xgb = joblib.load('xgboost_dns_classifier.joblib')
with open('dns_model_metadata.json', 'r') as f:
    meta = json.load(f)

queries = [
    'hello1111.hello2222.hello3333.com',
    'test1234.test5678.test9012.org',
    'word1234.word5678.word9012.net',
    'hello9999.world8888.test7777.com',
    'hello1234.hello1234.hello1234.com',
    'hello12345.world12345.test12345.com'
]

results = []
for q in queries:
    feats = extract_features(q)
    x_xgb = pd.DataFrame([feats])[meta['xgb_feature_cols']]
    prob = xgb.predict_proba(x_xgb)[0][1]
    is_tunneling = prob >= meta['xgb_threshold']
    results.append({'Query': q, 'Prob': prob, 'Tunnel': is_tunneling})

for r in results:
    if r['Tunnel']:
        print(f"MALICIOUS MATCH: {r['Query']} -> Prob: {r['Prob']:.4f}")
    else:
        print(f"FAILED: {r['Query']} -> Prob: {r['Prob']:.4f}")
