"""Listwise fit of role interactions on identical true candidate/anchor/donor graphs."""
import argparse
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize

from .stage import WORK,HERE,save,QUERY
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import components,FIT_END,TUNE_END,official_scorer
from ....choice_expert.evaluate import ranked_metrics

CODES=(257,258,256,512,768,1025,1280,1536,2048)
SCALES=(0.,.25,.5,1.,2.)
ARMS=('real','donor_sham','recipient_sham')
RIDGE=.02


def fields():
    edges=pl.read_parquet(WORK/'edges.parquet');d=np.load(WORK/'donor-marks.npy',mmap_mode='r');q=np.load(WORK/'recipient-marks.npy',mmap_mode='r')
    rows,back=np.unique(edges['row'].to_numpy(),return_inverse=True);R=len(rows)
    def total(v):return np.bincount(back,weights=v,minlength=R)
    age=q[:,0].astype('f4');g=d[:,0].astype('i4')-d[:,1];forward=g>0;close=np.abs(g)<=12
    w=(1+age/24)**-.5*(1+np.abs(g)/24)**-.5;den=total(w).clip(.01)
    def average(v):return (total(v*w)/den).astype('f4')
    bank=edges['bank'].to_numpy();anc=edges['anchor'].to_numpy();docs=edges['source_feed'].to_numpy()
    def nunique(v):
        key=(back.astype('u8')<<32)|v.astype('u8')
        return np.bincount((np.unique(key)>>32).astype('i4'),minlength=R)
    common=dict(old=np.log1p(total(bank==0)),recent=np.log1p(total(bank==1)),anchors=np.log1p(nunique(anc)),snapshots=np.log1p(nunique(docs)),
                age=average(age<=16),forward=average(forward),near=average(close),forward_near=average(forward&close),
                donor_anchor_repeat=average(d[:,10]>1),donor_candidate_repeat=average(d[:,11]>1),
                recipient_anchor_repeat=average(q[:,10]>1),recipient_later_action=average(q[:,6]>=0))
    for role,codes in [('qa',q[:,2]),('qa_sham',q[:,4]),('follow',q[:,6]),('da',d[:,2]),('dc',d[:,3]),('da_sham',d[:,4]),('dc_sham',d[:,5])]:
        for code in CODES:common[f'{role}_{code}']=average(codes==code)
    def interactions(a,c,u,v):
        exact=a==u;typ=(a>>8)==(u>>8);src=(a&255)==(u&255)
        ac=a==c;tt=(a>>8)==(c>>8);ss=(a&255)==(c&255);recipient_end=c==v;has=v>=0
        result=dict(shared_type=typ,shared_source=src,shared_exact=exact,candidate_is_query_role=c==u,
                    donor_same_type=tt,donor_same_source=ss,donor_same_role=ac,anchor_exact_same_role=exact&ac,
                    anchor_exact_type_changed=exact&~tt,anchor_exact_source_changed=exact&~ss,
                    anchor_exact_forward=exact&forward,anchor_exact_forward_near=exact&forward&close,
                    anchor_exact_forward_type_changed=exact&forward&~tt,anchor_exact_forward_source_changed=exact&forward&~ss,
                    anchor_exact_forward_same_role=exact&forward&ac,endpoint_matches_follow=has&recipient_end,
                    aligned_endpoints=exact&has&recipient_end,aligned_both_forward=exact&has&recipient_end&forward,
                    aligned_changed_forward=exact&has&recipient_end&forward&~ac,
                    aligned_type_forward=has&typ&((c>>8)==(v>>8))&forward,
                    aligned_source_forward=has&src&((c&255)==(v&255))&forward)
        for code in CODES:result[f'anchor_exact_candidate_{code}']=exact&(c==code)
        return {key:average(vv) for key,vv in result.items()}
    specs={'real':(d[:,2],d[:,3],q[:,2],q[:,6]),'donor_sham':(d[:,4],d[:,5],q[:,2],q[:,6]),'recipient_sham':(d[:,2],d[:,3],q[:,4],q[:,7])}
    np.save(WORK/'rows.npy',rows);np.save(WORK/'common.npy',np.column_stack(list(common.values())).astype('f4'))
    for k,v in specs.items():
        variables=interactions(*v);np.save(WORK/(k+'.npy'),np.column_stack(list(variables.values())))
    save(HERE/'features.json',dict(edges=len(edges),rows=len(rows),roles=list(variables),common=list(common),codes=list(CODES)))
    print('FEATURES',len(rows),len(common),len(variables),flush=True)


def ln_fit(base,f,y,X,positions,train):
    mask=train[positions];row=np.cumsum(train,dtype='i8')[positions[mask]]-1
    ff=f[train];b=base[train].astype('f8');label=y[train];a,n=components(ff);nf=len(a)
    x=np.asarray(X[mask],'f8');sc=np.maximum(.1,np.sqrt(np.mean(x*x,axis=0)));x/=sc
    weights=label/np.repeat(np.add.reduceat(label,a),n);q=np.repeat(np.arange(nf),n)
    def obj(w):
        z=b.copy();z[row]+=x@w;mx=np.maximum.reduceat(z,a);p=np.exp(z-mx[q]);den=np.add.reduceat(p,a)
        loss=float((mx+np.log(den)).mean()-(weights@z)/nf)+.5*RIDGE*w@w
        grad=x.T@((p[row]/den[q[row]]-weights[row])/nf)+RIDGE*w
        return loss,grad
    opt=minimize(obj,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1e-13,'gtol':3e-8,'maxiter':150})
    assert opt.success and np.isfinite(opt.x).all();return dict(scale=sc.tolist(),weight=opt.x.tolist(),loss=float(opt.fun),iterations=int(opt.nit))


def predictions(X,model,rows,N):
    data=np.zeros(N,'f8');data[rows]=np.asarray(X,'f8')@(np.array(model['weight'])/np.array(model['scale']));return data


def metrics(b,d,s,mask,f,i,y):
    return ranked_metrics((b[mask]+s*d[mask]).astype('f4'),f[mask],i[mask],y[mask])[0].mean()


def execute(action):
    d,b,train,_=make_baseline();f,i,y,cal,t=(d[k] for k in ['f','i','y','prior','t']);n=len(f);rows=np.load(WORK/'rows.npy')
    keys=pl.read_parquet(QUERY/'witness.parquet',columns=['feed_id','item_id']);np.testing.assert_array_equal(keys['feed_id'],f);np.testing.assert_array_equal(keys['item_id'],i)
    modes=['common',*ARMS];x={k:np.load(WORK/(k+'.npy'),mmap_mode='r') for k in modes};a,size=components(f)
    if action=='fit':
        params={'common':ln_fit(b,f,y,x['common'],rows,train)};g=predictions(x['common'],params['common'],rows,n)
        for k in ARMS:params[k]=ln_fit(b+g,f,y,x[k],rows,train)
    else:params=json.loads((HERE/'frozen.json').read_text())['model']
    vs={k:predictions(x[k],params[k],rows,n) for k in modes}
    def calibrate(anchor,s):
        grid=[float(metrics(anchor,s,w,cal,f,i,y)) for w in SCALES]
        return dict(alpha=SCALES[int(np.argmax(grid))],values=grid)
    if action=='fit':
        tuning={'common':calibrate(b,vs['common'])};common_base=b+tuning['common']['alpha']*vs['common']
        for k in ARMS:tuning[k]=calibrate(common_base,vs[k]);tuning[k+'_only']=calibrate(b,vs[k])
        tuning['difference']=calibrate(b,vs['real']-vs['donor_sham'])
        save(HERE/'frozen.json',dict(model=params,tuning=tuning,grid=list(SCALES),fit_feeds=int(train[a].sum()),cal_feeds=int(cal[a].sum())))
        print('FROZEN',{k:r['alpha'] for k,r in tuning.items()},flush=True);return
    w=json.loads((HERE/'frozen.json').read_text())['tuning'];ref=b+w['common']['alpha']*vs['common'];vals={'base':b,'common':ref}
    for k in ARMS:
        vals[k]=ref+w[k]['alpha']*vs[k];vals[k+'_only']=b+w[k+'_only']['alpha']*vs[k]
        vals[k+'_unit']=ref+vs[k];vals[k+'_same_weight']=ref+w['real']['alpha']*vs[k]
    vals['difference']=b+w['difference']['alpha']*(vs['real']-vs['donor_sham'])
    out={};judge=official_scorer();support=np.zeros(n,bool);support[rows]=True
    for wave,m in {'early':(t>FIT_END)&(t<=TUNE_END),'late':t>TUNE_END}.items():
        r={};ff,ii,yy=[v[m] for v in (f,i,y)];used=support[m];st,sz=components(ff)
        positive=np.add.reduceat(used*yy,st);nsup=np.add.reduceat(used.astype('i4'),st);eligible=(positive>0)&(positive<nsup);in_scope=np.repeat(eligible,sz)&used
        for tag,s in vals.items():
            s=s[m].astype('f4');nd,top=ranked_metrics(s,ff,ii,yy);full=float(judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=s)))['ndcg'])
            np.testing.assert_allclose(full,nd.mean(),atol=1e-12,rtol=0)
            nd1,top1=ranked_metrics(s[in_scope],ff[in_scope],ii[in_scope],yy[in_scope])
            if tag=='base':base=nd;bt=yy[top];sb=nd1;np.testing.assert_allclose(full,{'early':.3836177174603258,'late':.3829634213681394}[wave],rtol=0,atol=1e-12)
            r[tag]=dict(ndcg=full,delta=float((nd-base).mean()),positive_top1_fixed=int(((yy[top]>0)&(bt==0)).sum()),positive_top1_harmed=int(((yy[top]==0)&(bt>0)).sum()),
                  within_covered_set_ndcg=float(nd1.mean()),within_covered_set_delta=float((nd1-sb).mean()))
        out[wave]=dict(feeds=len(st),candidates=len(ff),supported=int(used.sum()),supported_positives=int(yy[used].sum()),covered_mix_feeds=int(eligible.sum()),
             modes=r,real_vs_common=r['real']['ndcg']-r['common']['ndcg'],real_vs_same_donor_control=r['real']['ndcg']-r['donor_sham_same_weight']['ndcg'],
             real_vs_donor_control_with_own_scale=r['real']['ndcg']-r['donor_sham']['ndcg'])
        print(wave,{k:round(v['delta'],7) for k,v in r.items()},flush=True)
    save(HERE/'results.json',out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['features','fit','evaluate']);mode=p.parse_args().mode
    fields() if mode=='features' else execute(mode)
