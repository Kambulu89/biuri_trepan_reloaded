"""Exploração feita DEPOIS de a frente 1 falhar (docs/v5/FRENTE1_DIAGNOSTICO.md §3). Só serve para gerar hipóteses; não é um critério."""
import sys,os; os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"); sys.path.insert(0,'.')
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from validation.v5.synthetics import SCENARIOS
def tree_draw(X,groups,n,rng):
    # Chow-Liu sobre as variáveis categóricas (blocos one-hot = uma variável)
    L=[];C=[]
    for g in groups:
        u,c=np.unique(X[:,list(g)],axis=0,return_inverse=True); L.append(u); C.append(np.asarray(c).reshape(-1))
    m=len(groups); N=len(X)
    def joint(i,j):
        t=np.zeros((len(L[i]),len(L[j]))); np.add.at(t,(C[i],C[j]),1); return t
    W=np.full((m,m),-np.inf)
    for i in range(m):
        for j in range(i+1,m):
            t=joint(i,j)/N; e=t.sum(1,keepdims=True)*t.sum(0,keepdims=True); k=t>0
            W[i,j]=W[j,i]=(t[k]*np.log(t[k]/e[k])).sum()-0.5*np.log(N)/N*(len(L[i])-1)*(len(L[j])-1)
    inside=[0]; order=[(0,-1)]
    while len(inside)<m:
        out=[j for j in range(m) if j not in inside]; S=W[np.ix_(inside,out)]; a,b=np.unravel_index(S.argmax(),S.shape)
        order.append((out[b],inside[a] if S[a,b]>0 else -1)); inside.append(out[b])
    Z=np.empty((n,X.shape[1])); K={}
    for j,p in order:
        if p<0: P=np.tile(np.bincount(C[j],minlength=len(L[j]))/N,(n,1))
        else:
            t=joint(p,j); marg=t.sum(0)/N; seen=t>0          # suaviza só pares já vistos: não cria combinações novas de pai-filho
            t=(t+0.5*marg*seen); t/=t.sum(1,keepdims=True); P=t[K[p]]
        c=(rng.random((n,1))>P.cumsum(1)).sum(1).clip(max=len(L[j])-1); K[j]=c; Z[:,list(groups[j])]=L[j][c]
    return Z
def case(a):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold,cross_val_predict
    from core.v5.discrete_manifold_sampler import DiscreteManifoldModel,infer_schema
    from core.v4.manifold_sampler import ManifoldDistributionModel
    s,n,seed=a; rng=np.random.default_rng([seed,n,sorted(SCENARIOS).index(s)]); X,imp=SCENARIOS[s](rng,n+1000); F,R=X[:n],X[n:]; sc=infer_schema(F)
    G=ManifoldDistributionModel("gmm",random_state=seed).fit(F); g=G.draw(1000)
    G=ManifoldDistributionModel("gmm",random_state=seed).fit(F); G.discrete_=np.zeros(F.shape[1],bool); raw=G._draw_unconstrained(1000)   # mesmo fluxo aleatório, sem arredondar
    r=g.copy()
    for b in sc.blocks: r[:,list(b)]=np.eye(len(b))[raw[:,list(b)].argmax(1)]
    Zs={'gmm':g,'gmm+blocos':r,'misto k<=5':DiscreteManifoldModel(sc,seed).fit(F).draw(1000),'misto k<=20':DiscreteManifoldModel(sc,seed,20).fit(F).draw(1000)}
    if all(sc.discrete):
        ib={j for b in sc.blocks for j in b}; gr=list(sc.blocks)+[(j,) for j in range(F.shape[1]) if j not in ib]
        Zs['arvore Chow-Liu']=tree_draw(F,gr,1000,np.random.default_rng(seed))
    y=np.repeat((0,1),1000); out=[]
    for k,Z in Zs.items():
        p=cross_val_predict(H(max_iter=60,random_state=0),np.vstack([R,Z]),y,cv=StratifiedKFold(5,shuffle=True,random_state=0),method='predict_proba')[:,1]
        out.append((s,n,k,abs(roc_auc_score(y,p)-.5),imp(Z).mean()))
    return out
if __name__=='__main__':
    import pandas as pd
    cs=[(s,n,k) for s in SCENARIOS for n in (100,800) for k in range(2001,2005)]
    with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as p: d=pd.DataFrame([r for x in p.map(case,cs) for r in x],columns=['s','n','k','d','imp'])
    print(d.pivot_table(index='s',columns='k',values='d').round(3)); print(d.pivot_table(index=['n','s'],columns='k',values='d').round(3)); print(d.pivot_table(index='s',columns='k',values='imp').round(3))
