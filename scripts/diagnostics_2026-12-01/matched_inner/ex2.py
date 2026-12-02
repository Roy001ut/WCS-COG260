import numpy as np,recover,pseudo2
recover.init(); from recover import ST
s=ST["sps"][(47,7)]
for w,n in enumerate(s.words):
    i=np.argmin(((s.X-s.focus[w])**2).sum(1)); print(n,"inside",s.y[i]==w,"nearest",s.X[i].round(0),s.words[s.y[i]])
    for t in range(3):
        f=pseudo2.pseudo(s.X,s.y,s.focus,len(s.words),np.random.default_rng(t))[w];j=np.argmin(((s.X-f)**2).sum(1));print("   ",f.round(0),s.words[s.y[j]])
print(s.X.mean(0),s.X.min(0),s.X.max(0))
