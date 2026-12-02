"""THROWAWAY spike for design B. Real naming, real focus vs matched pseudo-foci (same relative distance from the
word's centroid, same inside/outside status, random direction). H1 world: labels resampled from G-focus with
per-speaker sigma, pseudo-foci rebuilt from the resampled categories."""
import os,sys,time
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,r"C:\Users\roy\code_base\wcs_analysis\scripts")
from multiprocessing import Pool
import numpy as np,pandas as pd, wcs_models as M
from recover import fit_eval, ST, init
NP=4
def pseudo(X,y,focus,K,rng,k=5):
    """K x 3 pseudo-foci."""
    out=focus.copy()
    for w in range(K):
        mem=y==w
        if mem.sum()<2: continue
        c=X[mem].mean(0); inside=mem[np.argmin(((X-focus[w])**2).sum(1))]
        pool=np.flatnonzero(mem if inside else ~mem); pool=pool[np.linalg.norm(X[pool]-focus[w],axis=1)>1e-6];
        if len(pool)==0: continue
        d=np.linalg.norm(X[pool]-c,axis=1); t=np.linalg.norm(focus[w]-c)
        out[w]=X[rng.choice(pool[np.argsort(np.abs(d-t))[:k]])]
    return out
def run(key):
    sp=ST["sps"][key]; K=len(sp.words); R=[]
    if len(sp.y)<100: return R
    rng=np.random.default_rng(key[0]*1000+key[1])
    pi=M.log_prior(sp.y,K); ll=[M.picked(M.with_lapse(M.gauss_logp(sp.X,sp.focus,s,pi),.03),sp.y).sum() for s in M.SIGMA_GRID]; sig=M.SIGMA_GRID[int(np.argmax(ll))]
    for world in("real","H1"):
        if world=="real": y=sp.y
        else:
            p=np.exp(M.with_lapse(M.gauss_logp(sp.X,sp.focus,sig,pi),.03)); p/=p.sum(1,keepdims=True); y=np.array([rng.choice(K,p=q) for q in p])
        full=M.class_centroids(sp.X,y,K); n=len(y); ps=[pseudo(sp.X,y,sp.focus,K,rng) for _ in range(NP)]
        sh=np.mean([np.linalg.norm(p-sp.focus,axis=1).mean() for p in ps])
        for N in(20,60,int(.8*n)):
            o=rng.permutation(n)[:N]; te=np.setdiff1d(np.arange(n),o); tag={20:"20",60:"60"}.get(N,"80%"); g=lambda T: fit_eval(sp.X[o],y[o],sp.X[te],y[te],T,K,np.random.default_rng(1))
            r=dict(lnum=key[0],spkr=key[1],world=world,N=tag,sig=sig,shift=sh,D0=g(None),focus=g(sp.focus),ownfull=g(full),pseudo=np.mean([g(p) for p in ps])); R.append(r)
    return R
if __name__=="__main__":
    t=time.time(); p=pd.read_csv(r"C:\Users\roy\code_base\wcs_analysis\outputs\pilot_results.csv")[["lnum","spkr"]].drop_duplicates()
    with Pool(10,initializer=init) as P: R=[r for c in P.imap_unordered(run,list(map(tuple,p.to_numpy()))) for r in c]
    d=pd.DataFrame(R); d.to_pickle("pseudo2.pkl"); print(len(d)//6,"speakers",round(time.time()-t),"s; sigma",d.drop_duplicates(["lnum","spkr"]).sig.value_counts().sort_index().to_dict(),"mean focus-pseudo distance",d.groupby("world")["shift"].mean().round(1).to_dict())
    rng=np.random.default_rng(0); d=d.set_index(["lnum","spkr"])
    for wd in("real","H1"):
        for N in("20","60","80%"):
            e=d[(d.world==wd)&(d.N==N)]
            for a,b in(("focus","pseudo"),("focus","ownfull"),("pseudo","ownfull"),("focus","D0")):
                x=(e[a]-e[b]).dropna(); g=[v.to_numpy() for _,v in x.groupby(level="lnum")]
                bt=[np.mean([rng.choice(g[j],len(g[j])).mean() for j in rng.integers(len(g),size=len(g))]) for _ in range(1500)]
                print("%-5s N=%-4s %-6s- %-8s%+.4f [%+.4f,%+.4f]"%(wd,N,a,b,x.groupby(level="lnum").mean().mean(),*np.percentile(bt,[2.5,97.5])))
