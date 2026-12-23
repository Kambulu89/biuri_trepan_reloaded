import json,glob,itertools,collections,numpy as np
from scipy.stats import t as T
R='results/v4_41c/raw/'
def L(s): return [json.load(open(f)) for f in sorted(glob.glob(R+s+'/*/seed*.json'))]
v=lambda s:np.fromstring(s,dtype=int,sep=',')
def sc(p,y,o): p=v(p); return np.array([(p==y).mean(),(p==o).mean()])*100
def tab(r): y,o=v(r['y_true']),v(r['oracle_pred']); return {k:sc(p,y,o) for k,p in r['predictions'].items()}
def con(rs,a,refs,sel=lambda u:True):
    d=collections.defaultdict(list)
    for r in rs:
        if sel(r['unit']): d[r['unit']].append(r['s'][a]-np.mean([r['s'][x] for x in refs],0))
    K=len(d); m=np.mean([np.mean(x,0) for x in d.values()],0)
    se=np.sqrt(sum(np.var(x,axis=0,ddof=1)/len(x) for x in d.values()))/K
    df=sum(len(x)-1 for x in d.values()); q=T.ppf(.95,df)
    return f"{m.round(2)} LCB {(m-q*se).round(2)} UCB {(m+q*se).round(2)} df {df}"
e1,e2,e3=L('e1'),L('e2'),L('e3')
for r in e1+e2+e3: r['s']=tab(r)
P=[f'g_3b_perm{i}' for i in range(3)];Q=[f'g_1b_perm{i}' for i in range(3)]
for n,rs,a,ref in [('B1',e1,'g_3b',P),('B2',e1,'g_3b',['o_gmm']),('B3a',e1,'g_3b',['g_3b_rand']),('B3b',e1,'g_3b',['g_3b_spearman']),('B4',e1,'g_3b',['g_3b_oracle']),('B5',e1,'g_3b',['g_3a']),('A1',e1,'g_3a',['o_gmm']),('P1',e2,'g_1b',['o_gmm']),('P2',e2,'g_1b',Q),('P3',e2,'g_1b',['g_1b_learned'])]: print(n,con(rs,a,ref))
print('--descritivo por n'); 
for n in ('n300','n900'):
    for x in ('g_3b_oracle','g_3a'): print(n,'3b -',x,con(e1,'g_3b',[x],lambda u:n in u))
print('extra: 3b - Original',con(e1,'g_3b',['trepan_original'])); print('extra: O_gmm - Original',con(e1,'o_gmm',['trepan_original']))
print('--E3 H bootstrap exaustivo (4^4)')
for a,b in [('g_3a','o_gmm'),('g_3b','o_gmm'),('g_3b_perm0','o_gmm'),('g_3b_oracle','o_gmm'),('g_3b','g_3b_perm0'),('g_3b','g_3a')]:
    d=collections.defaultdict(list)
    for r in e3:
        h=[x for k,x in r['trees'].items() if isinstance(x,dict) and 'predictions' in x][0]; s=tab(h); d[r['unit']].append(s[a]-s[b])
    m=np.array([np.mean(x,0) for x in d.values()]); bs=np.array([m[list(i)].mean(0) for i in itertools.product(range(4),repeat=4)])
    print(a,'-',b,m.mean(0).round(2),'IC',np.percentile(bs,[2.5,97.5],axis=0).T.round(2).tolist())
print('--integridade')
for n,rs in (('e1',e1),('e2',e2),('e3',e3)):
    bad=lab=0
    for r in rs:
        ids={x.get('oracle_id') for x in r['rows'].values() if x.get('oracle_id')}; bad+=len(ids)!=1
        lab+=any(x.get('uses_real_labels_for_training') for a,x in r['rows'].items() if a.startswith(('o_gmm','g_')))
    print(n,len(rs),'oraculos≠',bad,'rotulos reais',lab)
    print('  consultas médias',{a:int(np.mean([r['trees'][a]['membership_queries'] for r in rs])) for a in rs[0]['trees'] if 'membership_queries' in rs[0]['trees'][a]})
    print('  oracle_queries', {a:int(np.mean([r['rows'][a].get('oracle_queries') or 0 for r in rs])) for a in rs[0]['rows']})
print('linhas derivadas E1',np.mean([r['controls']['g_3b_oracle']['g_3b_oracle']['oracle_rows'] for r in e1]))
print('proj',{k:x for k,x in e2[0]['trees']['g_1b']['v4_projection_audit'].items() if not isinstance(x,(list,dict))})
# acordo quando MLP erra/acerta
for a in ('o_gmm','g_3a','g_3b'):
    w=[];c=[]
    for r in e1:
        y,o,p=v(r['y_true']),v(r['oracle_pred']),v(r['predictions'][a]); w.append((p==y)[o!=y].mean()); c.append((p==y)[o==y].mean())
    print(a,'acerta onde MLP erra %.3f; onde MLP acerta %.3f'%(np.mean(w),np.mean(c)))
