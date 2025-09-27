# train_svm.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import Pipeline

df = pd.read_csv('flows.csv')

# Select numeric features
drop_cols = ['src_ip','dst_ip','label']
X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
y = df['label'].astype(int)

# Class imbalance
svm_clf = Pipeline([
    ('scaler', StandardScaler(with_mean=True, with_std=True)),
    ('svm', SVC(kernel='rbf', C=2.0, gamma='scale', probability=True, class_weight='balanced', random_state=42))
])

# Quick CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(svm_clf, X, y, cv=cv, scoring='f1')
print("CV F1 (mean±std):", np.mean(cv_scores), "±", np.std(cv_scores))

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
svm_clf.fit(X_tr, y_tr)
pred = svm_clf.predict(X_te)
proba = svm_clf.predict_proba(X_te)[:,1]
print(classification_report(y_te, pred, digits=4))
print("ROC AUC:", roc_auc_score(y_te, proba))

# Save model
import joblib
joblib.dump(svm_clf, 'svm_flow_detector.joblib')