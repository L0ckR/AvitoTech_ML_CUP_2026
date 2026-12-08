"""Adjacent and endpoint-disjoint state changes, tangent projection, chronological donor, personal-center reversion."""
import json
import numpy as np
from .data import WORK,HERE,normalize,CUT
from .donor import tangent,transport,dot


def sample(a,donor,part,four,rng):
    rows=np.flatnonzero(a[part]&(a['prev']>=0)&(a['nex']>=0)&(donor>=0)&((a['earlier']>=0) if four else True))
    # Choose one midpoint per buyer uniformly, independently of vector directions.
    rows=rng.permutation(rows);_,k=np.unique(a['uid'][rows],return_index=True);rows=rows[k];p=a['prev'][rows];n=a['nex'][rows]
    co=dot(normalize(a['vec'][p]),normalize(a['vec'][rows]));cn=dot(normalize(a['vec'][n]),normalize(a['vec'][rows]));return rows[(co<.99999)&(cn<.99999)]


def prepare(a,d,rows,M,center,four):
    cur=normalize(a['vec'][rows]);prev=normalize(a['vec'][a['prev'][rows]]);nxt=normalize(a['vec'][a['nex'][rows]]);dc=normalize(a['vec'][d[rows]]);do=normalize(a['vec'][a['prev'][d[rows]]]);
    obs=tangent(prev,cur);f=tangent(nxt,cur);uf=normalize(f);uo=normalize(obs);foreign=normalize(transport(tangent(do,dc),dc,cur));mean=normalize(tangent(np.broadcast_to(center,cur.shape),cur));dep=normalize(tangent(np.column_stack([cur,np.ones(len(rows),'f4')])@M,cur));days=(a['time'][rows]-a['time'][a['prev'][rows]])/86400;future_days=(a['time'][a['nex'][rows]]-a['time'][rows])/86400
    c,dn=dot(prev,cur),dot(nxt,cur);mag=np.sqrt((1-c*c).clip(0));age=np.log1p(days).astype('f4');age=age-np.log(3.);features={'mean':mean,'population':dep,'previous':uo,'previous_size':uo*mag[:,None],'previous_age':uo*age[:,None],'foreign':foreign,'foreign_size':foreign*mag[:,None],'foreign_age':foreign*age[:,None]}
    info={'old_angle':c,'age_days':days,'future_days':future_days,'raw_back_to_next':dot(normalize(prev-cur),normalize(nxt-cur)),'radial_null_raw_cos':.5*np.sqrt(((1-c)*(1-dn)).clip(0)),'tangent_back_to_next':dot(uo,uf),'foreign_back_to_next':dot(foreign,uf),'population_to_next':dot(dep,uf),'global_to_next':dot(mean,uf)}
    if four:
        second=normalize(a['vec'][a['earlier'][rows]]);remote=tangent(second,cur);baseline=tangent((second+prev)*.5,cur);bp=normalize(baseline)
        # Parallel transport a genuinely disjoint earlier forward increment (A->B) to the midpoint C.
        earlier_forward=-tangent(second,prev);disjoint=normalize(transport(earlier_forward,prev,cur));residual=normalize(uo-dot(uo,bp)[:,None]*bp)
        features.update(personal_mean=bp,personal_mean_size=baseline,earlier=normalize(remote),immediate_residual=residual,disjoint=disjoint)
        info.update(personal_center_to_next=dot(bp,uf),older_to_next=dot(normalize(remote),uf),immediate_residual_to_next=dot(residual,uf),disjoint_forward_to_next=dot(disjoint,uf),immediate_minus_older=dot(uo-normalize(remote),uf))
    return features,f,info


def linear_fit(x,y,names):
    # One scalar per direction; complete-buyer folds prevent leakage through coordinate labels.
    gram=np.array([[np.einsum('ij,ij->',x[k],x[j],dtype='f8')/len(y) for j in names] for k in names]);cross=np.array([np.einsum('ij,ij->',x[k],y,dtype='f8')/len(y) for k in names]);return np.linalg.solve(gram+np.eye(len(names))*.002,cross)


def main():
    with np.load(WORK/'train.npz') as f:a=dict(f)
    donor=np.load(WORK/'train-donor.npy');rng=np.random.default_rng(80015);pop=sample(a,donor,'fit',False,rng);cur=normalize(a['vec'][pop]);nxt=normalize(a['vec'][a['nex'][pop]]);p=np.column_stack([cur,np.ones(len(cur),'f4')]);M=np.linalg.solve(p.T@p+np.eye(129,dtype='f4')*5,p.T@tangent(nxt,cur));center=normalize(cur.mean(0));np.savez(WORK/'population.npz',M=M,center=center)
    report={}
    for label,four in [('triples',False),('quadruples',True)]:
        a1=sample(a,donor,'fit',four,rng);a2=sample(a,donor,'held',four,rng);assert not np.intersect1d(a['uid'][a1],a['uid'][a2]).size
        x1,y1,info1=prepare(a,donor,a1,M,center,four);x2,y2,info=prepare(a,donor,a2,M,center,four);stats={k:float(v.mean()) for k,v in info.items()};sets={'population':['mean','population'],'foreign':['mean','population','foreign','foreign_size','foreign_age'],'own':['mean','population','previous','previous_size','previous_age']}
        if four:
            sets.update(center=['mean','population','personal_mean','personal_mean_size'],center_and_order=['mean','population','personal_mean','personal_mean_size','immediate_residual'],center_and_disjoint=['mean','population','personal_mean','personal_mean_size','disjoint'])
        models={};total=float((y2*y2).sum())
        for arm,names in sets.items():
            w=linear_fit(x1,y1,names);pred=sum(x2[k]*v for k,v in zip(names,w));models[arm]=dict(weights=dict(zip(names,w)),r2_vs_zero=1-float(((y2-pred)**2).sum())/total,avg_cos=float(dot(normalize(pred),normalize(y2)).mean()))
        by_age={}
        for low,high in [(0,1),(1,3),(3,7),(7,30)]:
            sel=(info['age_days']>=low)&(info['age_days']<high);by_age[str(low)]=dict(buyers=int(sel.sum()),**{k:float(v[sel].mean()) for k,v in info.items() if k not in ('age_days','future_days')})
        report[label]=dict(fit_buyers=len(a1),held_buyers=len(a2),observed=stats,prediction=models,by_prior_age_days=by_age)
    (HERE/'geometry.json').write_text(json.dumps(report,indent=2)+'\n');print([(k,v['held_buyers'],v['observed']['tangent_back_to_next'],{a:round(m['r2_vs_zero'],3) for a,m in v['prediction'].items()}) for k,v in report.items()])

if __name__=='__main__':main()
