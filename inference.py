import pandas as pd, joblib, numpy as np

model = joblib.load('svm_flow_detector.joblib')
df = pd.read_csv('new_flows.csv')
ids = df[['src_ip','dst_ip','src_port','dst_port']] if set(['src_ip','dst_ip','src_port','dst_port']).issubset(df.columns) else None

X = df.drop(columns=[c for c in ['src_ip','dst_ip','src_port','dst_port','label'] if c in df.columns])
proba = model.predict_proba(X)[:,1]
pred = (proba >= 0.5).astype(int)
out = df.copy(); out['malicious_prob']=proba; out['prediction']=pred
out.sort_values('malicious_prob', ascending=False).head(20).to_csv('top_alerts.csv', index=False)

print(out[['malicious_prob','prediction']].describe())