import pandas as pd, numpy as np, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

df = pd.read_csv('flows.csv')
drop_cols = ['src_ip','dst_ip','label']
X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore').values.astype(np.float32)
y = df['label'].astype(int).values

scaler = StandardScaler().fit(X)
Xn = scaler.transform(X)

Xtr, Xte, ytr, yte = train_test_split(Xn, y, test_size=0.25, random_state=42, stratify=y)
Xtr_t = torch.tensor(Xtr); Xte_t = torch.tensor(Xte)

latent_dim = min(16, Xtr.shape[1]//2 or 8)
class AE(nn.Module):
    def __init__(self, d_in, d_lat):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Linear(64, d_lat))
        self.dec = nn.Sequential(nn.Linear(d_lat, 64), nn.ReLU(), nn.Linear(64, d_in))
    def forward(self, x): 
        z = self.enc(x); xhat = self.dec(z); return xhat, z

ae = AE(Xtr.shape[1], latent_dim)
opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
crit = nn.MSELoss()

for epoch in range(50):
    ae.train(); opt.zero_grad()
    xhat, z = ae(Xtr_t)
    loss = crit(xhat, Xtr_t)
    loss.backward(); opt.step()

ae.eval()
with torch.no_grad():
    _, ztr = ae(Xtr_t); _, zte = ae(Xte_t)
Ztr, Zte = ztr.numpy(), zte.numpy()

svm = SVC(kernel='rbf', C=2.0, gamma='scale', class_weight='balanced')
svm.fit(Ztr, ytr)
pred = svm.predict(Zte)
print("F1 on AE embeddings:", f1_score(yte, pred))