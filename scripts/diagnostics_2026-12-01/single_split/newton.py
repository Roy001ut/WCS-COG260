import sys,time; sys.path.insert(0,r'C:\Users\roy\code_base\wcs_analysis\scripts')
import numpy as np, wcs_models as M
from scipy.special import logsumexp
def newton(X,y,K,T,lam,br=1e-4,tol=1e-6,maxit=100):
    n=len(y); A=np.hstack([X,np.ones((n,1))]); Y=np.eye(K)[y]
    T0=np.hstack([np.nan_to_num(T),np.zeros((K,1))]); r=np.array([lam]*3+[br]); P=np.tile(2*r,K)
    def f(B):
        lp=A@B.T; lp=lp-logsumexp(lp,axis=1,keepdims=True); return -(lp*Y).sum()+(r*(B-T0)**2).sum(),lp
    B=T0.copy(); v,lp=f(B)
    for it in range(maxit):
        p=np.exp(lp); g=(p-Y).T@A+2*r*(B-T0)
        if np.abs(g).max()<tol: break
        # H[(k,i),(l,j)] = sum_n (p_k d_kl - p_k p_l) a_i a_j
        PA=(p[:,:,None]*A[:,None,:]).reshape(n,-1)
        H=-PA.T@PA
        for k in range(K): H[4*k:4*k+4,4*k:4*k+4]+=(A*p[:,[k]]).T@A
        H[np.diag_indices(4*K)]+=P
        d=-np.linalg.solve(H,g.ravel()).reshape(K,4); t=1.; sl=(g*d).sum()
        while True:
            nv,nlp=f(B+t*d)
            if nv<=v+1e-4*t*sl or t<1e-8: break
            t/=2
        B=B+t*d; v,lp=nv,nlp
    return B[:,:3],B[:,3],np.abs(g).max(),it,v
if __name__=='__main__':
    sps,_,_=M.build_speakers(); rng=np.random.default_rng(1)
    pick=[sps[i] for i in rng.choice(len(sps),30,False)]
    for lam in (.1,1,10,100,1000,10000):
        R=[]
        for sp in pick:
            K=len(sp.words);T=np.zeros((K,3)); t=time.time(); W,b,g,it,v=newton(sp.X,sp.y,K,T,lam); s=time.time()-t
            W2,b2=M.fit_softmax(sp.X,sp.y,K,T,lam); lp=sp.X@W2.T+b2; lp-=logsumexp(lp,axis=1,keepdims=True)
            v2=-lp[np.arange(len(sp.y)),sp.y].sum()+lam*(W2**2).sum()+1e-4*(b2**2).sum()
            q=sp.X@W.T+b; q-=logsumexp(q,axis=1,keepdims=True)
            R.append((g,it,s*1e3,v2-v,np.abs(np.exp(q)-np.exp(lp)).max()))
        R=np.array(R); print(lam,'max g %.1e  it %.0f  ms %.1f  obj gap mean %.4f max %.4f  max prob diff %.4f'%(R[:,0].max(),R[:,1].mean(),R[:,2].mean(),R[:,3].mean(),R[:,3].max(),R[:,4].max()))
