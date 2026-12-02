import numpy as np,pandas as pd,recover,wcs_models as M
from pseudo import pseudo
recover.init(); from recover import ST
import pseudo2
keys=list(map(tuple,pd.read_csv(r"C:\Users\roy\code_base\wcs_analysis\outputs\pilot_results.csv")[["lnum","spkr"]].drop_duplicates().to_numpy()))
same=tot=small=ins=0;gap=[];gap2=[]
for k in keys:
    s=ST["sps"][k]
    if len(s.y)<100: continue
    K=len(s.words);r=np.random.default_rng(0);p=pseudo(s.X,s.y,s.focus,K,r);q=pseudo2.pseudo(s.X,s.y,s.focus,K,r)
    for w in range(K):
        m=s.y==w;tot+=1;same+=np.allclose(p[w],s.focus[w]);small+=m.sum()<6
        if m.sum():
            c=s.X[m].mean(0);ins+=m[np.argmin(((s.X-s.focus[w])**2).sum(1))]
            gap2.append(abs(np.linalg.norm(q[w]-c)-np.linalg.norm(s.focus[w]-c)))
print("same",same/tot,"small",small/tot,"inside",ins/tot,"dist gap",np.percentile(gap2,[50,90,99]))
s=ST["sps"][keys[0]];print(keys[0],[a for a in dir(s) if a[0]!='_'])
for w,n in enumerate(s.words):
    m=s.y==w;c=s.X[m].mean(0) if m.any() else np.nan
    print(n,m.sum(),np.round(c,0),"focus",np.round(s.focus[w],0),np.round(np.linalg.norm(s.focus[w]-c),1))
    for t in range(3):
        f=pseudo2.pseudo(s.X,s.y,s.focus,len(s.words),np.random.default_rng(t))[w];print("    fake",np.round(f,0),np.round(np.linalg.norm(f-c),1))
