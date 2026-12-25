import json,glob,hashlib,itertools,sys,collections
import numpy as np
from scipy import stats
R=sys.argv[1]; D=collections.defaultdict(lambda: collections.defaultdict(dict)); pre=set(); plat=set(); vers=set(); S={}
for f in glob.glob(R+'/raw/*/*/seed*/result.json'):
    b=open(f,'rb').read(); u=json.load(open(f.replace('result.json','UNIT_SHA256.json')))
    assert hashlib.sha256(b).hexdigest()==u['result.json']
    r=json.loads(b); p=f.split('/'); st,cfg,seed=p[-4],p[-3],int(p[-2][4:])
    assert (st,cfg,seed)==(r['study'],r['unit'],r['seed'])
    pre.add(r['prereg_sha256']); plat.add(r['manifest']['platform']); vers.add(json.dumps(r['manifest']['library_versions'],sort_keys=True))
    g=lambda s:[int(x) for x in s.split(',')]
    y,o=g(r['y_true']),g(r['oracle_pred']); cl=sorted(set(y)); m={}
    for a,q in r['predictions'].items():
        q=g(q); assert len(q)==len(y)
        rec=[sum(1 for t,v in zip(y,q) if t==c and v==c)/y.count(c) for c in cl]
        m[a]=(100*sum(t==v for t,v in zip(y,q))/len(y),100*sum(t==v for t,v in zip(o,q))/len(y),100*sum(rec)/len(rec))
    D[st][cfg][seed]=m
print('prereg',pre,'plat',plat,'versoes',len(vers))
for st in 'f1','f2','f3': print(st,sum(len(v) for v in D[st].values()),{c:(min(v),max(v),len(v)) for c,v in sorted(D[st].items())})
def con(st,a,refs,keep=lambda c:True):
    ms=[];se=0;n=0;H=0
    for c,v in D[st].items():
        if not keep(c): continue
        d=np.array([[m[a][i]-sum(m[r][i] for r in refs)/len(refs) for i in range(3)] for m in v.values()])
        ms.append(d.mean(0)); se=se+d.var(0,ddof=1)/len(d); n+=len(d);H+=1
    mu=np.mean(ms,0); se=np.sqrt(se)/H; t=stats.t.ppf(.95,n-H)
    return ' | '.join(f'{x:+.2f} [{x-t*s:+.3f}; {x+t*s:+.3f}]' for x,s in zip(mu,se))+f'  n={n}'
eq=lambda c:'_r1_' in c; sk=lambda c:not eq(c)
for h,a in dict(L1=('f2','base',['g3a_s'],eq),L2=('f2','base',['g3a_s'],sk),L3=('f2','base',['base_v1']),S1=('f2','base',['g3a_l']),
  R1=('f1','R',['R_perm0','R_perm1','R_perm2']),R2=('f1','R',['base']),R3=('f1','R',['R_mlp']),C1=('f1','R_mlp',['base'])).items(): print(h,con(*a))
print('L3 por equilibrio (descritivo): eq',con('f2','base',['base_v1'],eq),'\n  des',con('f2','base',['base_v1'],sk))
for a,b in (('base','g3a_s'),('base','g3a_l'),('R','base'),('R_mlp','base')):
    v=np.array([np.mean([[m[a][i]-m[b][i] for i in (0,1)] for m in s.values()],0) for s in D['f3'].values()])
    B=np.array([v[list(ix)].mean(0) for ix in itertools.product(range(4),repeat=4)])
    print('F3',a,b,v.mean(0).round(2),np.percentile(B,[2.5,97.5],axis=0).T.round(2).tolist())
def hier(st,x):
    c=collections.Counter()
    for v in D[st].values():
        for m in v.values():
            X,O,C=m[x],m['trepan_original'],m['c45']; acc=X[0]>O[0] and X[0]>C[0]; fid=X[1]>O[1] and X[1]>C[1]
            c['INFEASIBLE' if O[0]<=C[0] else 'SATISF' if acc and fid else 'TRADEOFF' if acc or fid else 'NOT']+=1
    return dict(c)
for st in 'f1','f3':
    for x in ('R','base','R_perm0','R_mlp','g3a','g'): print('hier',st,x,hier(st,x))
print('4 desigualdades directas R (acc e fid > Original e C4.5):',{st:sum(all(m['R'][i]>m[b][i] for i in(0,1) for b in('trepan_original','c45')) for v in D[st].values() for m in v.values()) for st in('f1','f3')})
