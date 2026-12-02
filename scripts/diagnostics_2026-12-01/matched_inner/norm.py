"""Exemplar sum vs mean (prior = category size vs uniform), same for G-cent; pilot sample, matched inner CV."""
import os,sys
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,r"C:\Users\roy\code_base\wcs_analysis\scripts")
from multiprocessing import Pool
import numpy as np,pandas as pd, wcs_models as M, patch
M.EPS_GRID=np.array([1e-3,1e-2,3e-2,.1,.2]); ST={}
def init():
    s,c,_=M.build_speakers(); ST.update(sps={(x.lnum,x.spkr):x for x in s},chips=c)
def kmean(Xe,Xf,yf,h,K):
    z=M.kde_logp(Xe,Xf,yf,h,K); n=np.bincount(yf,minlength=K).astype(float)
    with np.errstate(divide='ignore'): z=np.where(n>0,z-np.log(np.maximum(n,1)),-np.inf)
    return M._normalise(z)
def e_mean(sp,Xtr,ytr,Xte,seed): return M._fit_and_predict(kmean,M.H_GRID,Xtr,ytr,Xte,len(sp.words),seed) if 0 else M._fit_and_predict(lambda h,Xf,yf,Xe,K:kmean(Xe,Xf,yf,h,K),M.H_GRID,Xtr,ytr,Xte,len(sp.words),seed)
def g_unif(sp,Xtr,ytr,Xte,seed): return M._fit_and_predict(lambda s,Xf,yf,Xe,K:M.gauss_logp(Xe,M.class_centroids(Xf,yf,K),s,np.zeros(K)),M.SIGMA_GRID,Xtr,ytr,Xte,len(sp.words),seed)
MD={"E-sum":M.e_kde,"E-mean":e_mean,"G-prior":M.g_cent,"G-unif":g_unif}
def run(k):
    sp=ST["sps"][k]; patch.CUR["strip"]={tuple(r):f for r,f in zip(sp.X,M.blocked_folds(sp.cnum,ST["chips"]))}; R=[]
    for sc in("random","blocked"):
        patch.CUR["scheme"]=sc; o,i=M.evaluate_speaker(sp,sc,ST["chips"],models=MD)
        n=np.bincount(sp.y,minlength=len(sp.words))[sp.y]; small=n<=np.median(np.bincount(sp.y))
        for m,v in o.items():
            for tag,mk in(("all",np.ones(len(v),bool)),("small",small)):
                if np.isfinite(v[mk]).any(): R.append((k[0],k[1],sc,m,tag,np.nanmean(v[mk])))
    return R
if __name__=="__main__":
    p=pd.read_csv(r"C:\Users\roy\code_base\wcs_analysis\outputs\pilot_results.csv")[["lnum","spkr"]].drop_duplicates()
    with Pool(10,initializer=init) as P: R=[r for c in P.imap_unordered(run,list(map(tuple,p.to_numpy()))) for r in c]
    d=pd.DataFrame(R,columns=["lnum","spkr","sc","m","tag","b"]); w=d.pivot_table(index=["sc","tag","lnum","spkr"],columns="m",values="b")
    print(w.groupby(["sc","tag","lnum"]).mean().groupby(["sc","tag"]).mean().round(4))
    rng=np.random.default_rng(0)
    for sc in("random","blocked"):
        for a,b in(("E-mean","E-sum"),("G-unif","G-prior"),("G-prior","E-sum"),("G-unif","E-mean")):
            x=(w.loc[(sc,"all")][a]-w.loc[(sc,"all")][b]).dropna(); g=[v.to_numpy() for _,v in x.groupby(level="lnum")]
            bt=[np.mean([rng.choice(g[j],len(g[j])).mean() for j in rng.integers(len(g),size=len(g))]) for _ in range(2000)]
            print(sc,a,'-',b,'%+.4f [%+.4f,%+.4f]'%(x.groupby(level="lnum").mean().mean(),*np.percentile(bt,[2.5,97.5])))
