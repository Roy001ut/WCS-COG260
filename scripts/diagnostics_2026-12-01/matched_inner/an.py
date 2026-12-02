import pandas as pd, numpy as np, os
d=pd.read_pickle(os.path.join(os.path.dirname(os.path.abspath(__file__)),'diag.pkl'))
w=d.pivot_table(index=['scheme','lnum','spkr'],columns='model',values='bits')
p=pd.read_csv(r'C:\Users\roy\code_base\wcs_analysis\outputs\pilot_results.csv').pivot_table(index=['scheme','lnum','spkr'],columns='model',values='bits')
rng=np.random.default_rng(0)
def st(x):
    m=x.groupby(level='lnum').mean().to_numpy(); o=m.mean()
    g=[v.to_numpy() for _,v in x.groupby(level='lnum')]
    b=[np.mean([rng.choice(g[j],len(g[j])).mean() for j in rng.integers(len(g),size=len(g))]) for _ in range(1500)]
    n=np.abs((rng.choice([-1,1],size=(20000,len(m)))*m).mean(1)); return o,*np.percentile(b,[2.5,97.5]),(np.sum(n>=abs(o))+1)/20001
for sc in ('random','blocked'):
    print(sc, w.loc[sc].groupby(level='lnum').mean().mean().round(4).to_dict())
    x=w.loc[sc]; kd=x['E-kde']; print('   Gcent-Ekde %+.4f [%+.4f,%+.4f] p=%.4f'%st((x['G-cent']-kd).dropna()))
    for a,b in [('D-lang','D-cent'),('D-focus','D-cent'),('D-langcent','D-cent'),('D-lang','D-langcent'),('D-ownfull','D-cent'),('D-focus','D-ownfull'),('D-lang','D-0'),('D-cent','D-0')]:
        print('  %-11s- %-11s %+.4f [%+.4f,%+.4f] p=%.4f'%(a,b,*st((x[a]-x[b]).dropna())))
    print('   D-0 - Ekde(pilot) %+.4f [%+.4f,%+.4f] p=%.4f'%st((x['D-0']-kd).dropna()))
    for m in ('D-0','D-cent','D-lang'):
        q=d[(d.scheme==sc)&(d.model==m)]
        L=pd.Series(np.concatenate(q.lam.to_list())).value_counts(normalize=True).sort_index().round(2).to_dict()
        S=pd.Series(np.concatenate(q.s.to_list())).round(6).value_counts(normalize=True).sort_index().round(2).to_dict()
        E=pd.Series(np.concatenate(q.eps.to_list())).value_counts(normalize=True).sort_index().round(2).to_dict()
        print('   ',m,'lam',L,'s',S,'eps',E)
print('worst speakers', w['D-0'].nsmallest(5).to_dict())
