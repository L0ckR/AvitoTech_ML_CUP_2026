import json
import numpy as np
import polars as pl
from .data import HERE,WORK,ORIGINAL,EXACT,VAL
from .holdout import mapping
from ..choice_expert.evaluate import components,ranked_metrics,official_scorer,FIT_END,TUNE_END,calibration,centered
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,depths,HERE as ATH
from ..organic_choices.evaluate import baselines
ALPHA=16.;REG=10.
def normalized(v):return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(1e-10)
def main():
    z=np.load(WORK/'graph.npz');vec=np.load(WORK/'vectors.npy',mmap_mode='r');gram=np.load(WORK/'gram.npy').astype('f8')+np.eye(vec.shape[1])*REG
    raw,fit,_,models,_=baselines();keys,old,new=arrays('val');no=~(old|new);f,it,y,t=(raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp'])
    assert keys.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    incumbent=apply(models['choice_release'],old,new,f,json.loads((ATH/'submission.json').read_text())['calibration'])
    st,n=components(f)
    maps=np.load(WORK/'map.npz');cats,perm=maps['cat'],maps['sham'];ids=z['ids'];old_ids=np.load(EXACT/'terms.npy');svd=np.load(ORIGINAL/'item-factors.npy',mmap_mode='r')
    oldidx=mapping(ids,old_ids)
    d=np.load(WORK/'hidden.npz');a,p,b=[d[k] for k in ['anchor','positive','negative']]
    concealed=~d['hit_positive']&~d['hit_negative'];values={}
    def cf(a,p,b):
        h=vec[a].astype('f8')@np.linalg.inv(gram)
        # Normal equations for one anchor reduce to Sherman-Morrison. The positive row factor cancels when ranking two candidates.
        shrink=(1+ALPHA)/(1+ALPHA*np.einsum('ij,ij->i',h,vec[a]))
        return shrink*np.einsum('ij,ij->i',h,vec[p]-vec[b])
    values['als']=cf(a,p,b);values['sham']=cf(perm[a],perm[p],perm[b])
    values['svd']=np.einsum('ij,ij->i',normalized(svd[oldidx[a]]),normalized(svd[oldidx[p]])-normalized(svd[oldidx[b]]))
    source={};degree=np.diff(z['offsets'])
    for subset,m in [('all',np.ones(len(a),bool)),('both_without_direct',concealed),('both_without_direct_and_target_degree_3_12',concealed&(degree[p]<=12)),('all_three_sham_ids_changed',concealed&(a!=perm[a])&(p!=perm[p])&(b!=perm[b]))]:
        report={tag:float(np.mean((v[m]>0)+.5*(v[m]==0))) for tag,v in values.items()}
        source[subset]=dict(pairs=int(m.sum()),accuracy=report,als_correct_sham_wrong=int(((values['als'][m]>0)&(values['sham'][m]<=0)).sum()),
                            als_wrong_sham_correct=int(((values['als'][m]<=0)&(values['sham'][m]>0)).sum()))
    print('hidden',source,flush=True)
    inp=pl.read_parquet(str(VAL/'*.parquet'),columns=['feed_id','history__item_id']).sort('feed_id')
    assert np.array_equal(inp['feed_id'].to_numpy(),f[st])
    ci=mapping(it,ids);sc={s:np.zeros(len(f),'f4') for s in ['als','sham','svd','svd_sham']};covered=np.zeros(len(f),bool);joint=np.zeros(len(f),bool)
    max_overlap=0
    for q,hist in enumerate(inp['history__item_id'].to_list()):
        rows=np.arange(st[q],st[q]+n[q]);c=ci[rows];valid=c>=0
        h=mapping(np.unique(np.asarray(hist)),ids);h=h[h>=0]
        if not len(h) or not valid.any():continue
        res=np.intersect1d(h,c[valid]);max_overlap=max(max_overlap,len(res))
        comparable=np.ones(valid.sum(),bool)
        for tag in sc:
            placebo=tag in ['sham','svd_sham']
            ht=perm[h] if placebo else h
            ct=perm[c[valid]] if placebo else c[valid]
            if tag.startswith('svd'):
                hi=oldidx[ht];hi=hi[hi>=0];ca=oldidx[ct]
                if not len(hi):
                    comparable[:]=False
                    continue
                vv=normalized(svd[hi]);x=normalized(vv.sum(0))
                vr=np.zeros(len(ca),'f4');keep=ca>=0;vr[keep]=normalized(svd[ca[keep]])@x
                nonzero=keep.copy();nonzero[keep]=np.any(svd[ca[keep]]!=0,axis=1);comparable&=nonzero&bool(np.any(x!=0))
            else:
                vv=vec[ht].astype('f8');x=np.linalg.solve(gram+ALPHA*vv.T@vv,(1+ALPHA)*vv.sum(0))
                vr=vec[ct]@x
                comparable&=np.any(vec[ct]!=0,axis=1)&bool(np.any(x!=0))
            sc[tag][rows[valid]]=vr
        covered[rows[valid]]=(vec[c[valid]]!=0).any(1)&bool(np.any(vec[h]!=0))
        joint[rows[valid]]=comparable
    assert max_overlap==0
    np.savez(WORK/'matched-scores.npz',**sc,covered=covered,joint=joint,nohit=no,base=incumbent,feed=f,item=it,target=y,time=t)
    pred={'base':incumbent};w={};features={};mask=no&covered
    for tag in ['als','sham','svd']:
        v=sc[tag]
        for split,m in [('all',covered),('nohit',mask)]:
            # Center on the supported subset of the slate so a cold item's absence is neutral and the crossing of a known-hit row is interpretable.
            cnt=np.add.reduceat(m.astype('i4'),st);avg=np.add.reduceat(np.where(m,v,0.).astype('f8'),st)/cnt.clip(1)
            name=tag+'_'+split;feat=np.where(m,v-np.repeat(avg,n),0.);features[name]=feat
            pred[name],w[name]=calibration(incumbent,feat,y,f,fit,st,n)
    for tag in ['sham','svd']:
        w0=w['als_nohit'];name=tag+'_common_weight'
        # One real coefficient, matched input variance, no refitting the control coefficient or its sign.
        feat=features[tag+'_nohit']
        pred[name]=(w0['base']*incumbent+w0['expert']*centered(feat,st,n)/w[tag+'_nohit']['scale']).astype('f4')
    waves={}
    for wave,ix in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[ix],it[ix],y[ix];latent=mask[ix];nh=no[ix];a0,sizes=components(ff);nd={};rk={};top={};official=official_scorer()
        for tag,v in pred.items():
            ss=v[ix];nd[tag],top[tag]=ranked_metrics(ss,ff,ii,yy);rk[tag]=depths(ss,ff,ii,yy)
            np.testing.assert_allclose(nd[tag].mean(),official(pl.DataFrame(dict(feed_id=ff,target=yy,score=ss)))['ndcg'],atol=1e-12,rtol=0)
        ideal=np.r_[1.,np.cumsum(1/np.log2(2+np.arange(sizes.max())))][np.add.reduceat(yy.astype(int),a0)]
        def comp(s,ref):
            r,b=rk[s],rk[ref];delta=nd[s]-nd[ref];change=yy*(1/np.log2(1+r)-1/np.log2(1+b))
            support=np.add.reduceat(change*nh,a0)/ideal
            return dict(ndcg=float(nd[s].mean()),delta=float(delta.mean()),no_direct_positive_contribution=float(support.mean()),witnessed_positive_contribution=float(delta.mean()-support.mean()),
                        first_fixed=int(((yy[top[s]]>0)&(yy[top[ref]]==0)).sum()),first_lost=int(((yy[top[s]]==0)&(yy[top[ref]]>0)).sum()),
                        deep_to_10=int(((b>30)&(r<=10)&(yy>0)).sum()),top10_to_deep=int(((b<=10)&(r>30)&(yy>0)).sum()),
                        deep_to_30=int(((b>30)&(r<=30)&(yy>0)).sum()),top30_to_deep=int(((b<=30)&(r>30)&(yy>0)).sum()))
        # Conditional full NDCG among unsupported competing items, one vote per feed.
        nd2={};used=nh
        for s,v in pred.items():
            n2,_=ranked_metrics(v[ix][used],ff[used],ii[used],yy[used]);nd2[s]=float(n2.mean())
        waves[wave]=dict(feeds=len(a0),candidates=len(ff),base=float(nd['base'].mean()),no_direct_rows=int(nh.sum()),no_direct_positives=int(yy[nh].sum()),covered_no_direct_rows=int(latent.sum()),
                         covered_no_direct_positives=int(yy[latent].sum()),covered_no_direct_deep=int(((yy>0)&latent&(rk['base']>30)).sum()),to_base={s:comp(s,'base') for s in pred if s!='base'},
                         real_to_controls={s:comp('als_nohit',s) for s in ['sham_nohit','svd_nohit','sham_common_weight','svd_common_weight']},only_non_direct_ndcg=nd2)
    out=dict(source=source,fit_feeds=int(fit[st].sum()),weights=w,max_official_exact_history_overlap=max_overlap,waves=waves)
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print([(k,v['to_base']['als_nohit'],v['real_to_controls']['sham_nohit']) for k,v in waves.items()],flush=True)
if __name__=='__main__':main()
