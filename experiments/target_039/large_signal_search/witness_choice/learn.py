"""Learn conditional choice on nearby actually exposed alternatives, then check unchanged full validation slates."""
import json
import numpy as np
import polars as pl
import lightgbm as lgb
from .stage import WORK,HERE,KEY,ID
from ..analog_witness.evaluate import flags,frozen
from ..exact_covisits.recent.release import apply,depths
from ..exact_covisits.recent.data import HERE as EXACT
from ..cross_category_audience.evaluate import combine
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,ranked_metrics,official_scorer,BINS,transfer
from ..organic_choices.evaluate import baselines

STATIC=['category_id',*[f'f{i}' for i in range(1,6)],'cos',*[f'percent_f{i}' for i in range(1,6)],'percent_cos']
def get(split,bank):
    d=pl.read_parquet(WORK/split/'rows.parquet')
    arr=np.memmap(WORK/split/(bank+'.bin'),mode='r',dtype='f4').reshape(-1,29)
    assert len(arr)==len(d)
    assert np.array_equal(arr[:,1]>0,arr[:,2]>0)
    return d,arr
def permutation(q,z):
    rng=np.random.default_rng(17422)
    bucket=np.floor(np.log2(1+z[:,0])).astype('i4');idx=np.lexsort((rng.random(len(q)),bucket,z[:,1],q))
    sq=q[idx];sf=z[idx,1];sb=bucket[idx];st=np.r_[0,np.flatnonzero((sq[1:]!=sq[:-1])|(sf[1:]!=sf[:-1])|(sb[1:]!=sb[:-1]))+1]
    take=np.roll(idx,-1);take[np.r_[st[1:]-1,len(idx)-1]]=idx[st]
    out=np.empty_like(take);out[idx]=take
    assert np.array_equal(q,q[out]) and np.array_equal(z[:,1],z[out,1])
    return out
def design(d,z,ids,tag,order):
    xx=d.select(STATIC).to_numpy()[ids].astype('f4')
    common=np.log1p(z[ids][:,[0,1,27,28]])
    if tag=='base':return np.column_stack((xx,common))
    vv=z[ids if tag=='real' else order[ids],2:27]
    return np.column_stack((xx,common,np.log1p(vv)))
def pairs(d,z):
    y,i,q,pos,cat=[d[k].to_numpy() for k in ['target',ID,'q','pos','category_id']]
    assert np.isfinite(pos).all() and np.all(pos>=0)
    rng=np.random.default_rng(829241);a,n=components(q)
    indices=[];groups=[];times=d['timestamp'].to_numpy();weights=[]
    for st,nn in zip(a,n):
        indices_feed=np.arange(st,st+nn)
        hits=indices_feed[(y[indices_feed]>0)&(i[indices_feed]>0)]
        neg=indices_feed[(y[indices_feed]==0)&(i[indices_feed]>0)]
        for h in hits:
            near=neg[(abs(pos[neg]-pos[h])<=5)&(pos[neg]!=pos[h])&(i[neg]!=i[h])]
            if not len(near):continue
            # Ensure at least one near competitor with the same evidence when it exists.
            pref=near[(z[near,1]==z[h,1]) & (cat[near]==cat[h])]
            if not len(pref):pref=near[z[near,1]==z[h,1]]
            rng.shuffle(near);chosen=list(near[:4])
            if len(pref) and not np.isin(chosen,pref).any():chosen[-1]=rng.choice(pref)
            indices.extend([h,*chosen]);groups.append(1+len(chosen));weights.extend([1/len(hits)]*(1+len(chosen)))
    ix=np.asarray(indices);g=np.asarray(groups);start=np.r_[0,np.cumsum(g)[:-1]]
    chop=np.sort(times[a])[len(a)*2//3]
    train=times[ix[start]]<chop
    return ix,g,train,np.asarray(weights),int(chop)
def seed_fit(x,label,g,weights):
    spec=dict(objective='lambdarank',learning_rate=.055,num_leaves=31,lambda_l2=12,
              min_data_in_leaf=110,max_bin=75,verbosity=-1,force_col_wise=True,num_threads=4,seed=71857,label_gain=[0,1])
    return lgb.train(spec,lgb.Dataset(x,label=label,weight=weights/weights.mean(),group=g,categorical_feature=[0]),num_boost_round=165)
def pair_diagnostic(z,s,group,weight):
    a=np.r_[0,np.cumsum(group)[:-1]];rep=np.repeat(a,group)
    t=np.arange(len(z))!=rep;offers=(z[:,1]>0)|(z[rep,1]>0)
    ww=np.repeat(weight[a]/(group-1),group)
    def result(m):
        return dict(pairs=int(m.sum()),accuracy={k:float(np.average((v[rep[m]]>v[m])+.5*(v[rep[m]]==v[m]),weights=ww[m])) for k,v in s.items()})
    return {'all':result(t),'supported':result(t&offers),'both_supported':result(t&(z[:,1]>0)&(z[rep,1]>0))}
def evaluate(out):
    raw,fit,_,bases,_=baselines()
    f,i,t,y=[raw[k].to_numpy() for k in (KEY,ID,'timestamp','target')]
    w0=json.loads((EXACT/'submission.json').read_text())['calibration'];judge=official_scorer()
    bins=json.loads(BINS.read_text())['bins'];cal={}
    for bank in ['recent','lag']:
        d,z=get('val',bank); assert raw.select(KEY,ID,'target').equals(d.select(KEY,ID,'target').cast(raw.select(KEY,ID,'target').schema))
        old,new=flags('val',bank);np.testing.assert_array_equal(z[:,1]>0,new)
        ref=apply(bases['choice_release'],old,new,f,w0);s=np.load(WORK/('scores-'+bank+'.npz'))
        feature={k:s[k]-s['base'] for k in ['real','sham']}
        feature.update({'supported_real':feature['real']*new,'supported_sham':feature['sham']*new,'real_minus_permuted':s['real']-s['real_permuted']})
        produced={'ref':ref}
        for k,v in feature.items():
            if bank=='recent':produced[k],cal[k]=combine(ref.astype(float),[v],y,fit,f)
            else:produced[k]=frozen(ref,[v],f,cal[k])
        out[bank]={}
        for wave,keep in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
            ff,ii,yy=f[keep],i[keep],y[keep];a,n=components(ff);nd={};top={};ranks={}
            for k,ss in produced.items():
                vv=ss[keep];nd[k],top[k]=ranked_metrics(vv,ff,ii,yy);ranks[k]=depths(vv,ff,ii,yy)
                np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=vv)))['ndcg'],atol=1e-12,rtol=0)
            def contrast(k,r):
                dz=nd[k]-nd[r];return dict(ndcg=float(nd[k].mean()),delta=float(dz.mean()),public_lengths=transfer(dz,n,bins),top_fixed=int(((yy[top[k]]==1)&(yy[top[r]]==0)).sum()),top_lost=int(((yy[top[k]]==0)&(yy[top[r]]==1)).sum()),deep_entered_top10=int(((ranks[k]<=10)&(ranks[r]>30)&(yy==1)).sum()),top10_fell_deep=int(((ranks[k]>30)&(ranks[r]<=10)&(yy==1)).sum()))
            out[bank][wave]=dict(baseline=float(nd['ref'].mean()),feeds=len(n),vs_base={k:contrast(k,'ref') for k in feature},vs_sham=contrast('real','sham'))
    out['calibration']=cal
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print([(k,w,d['vs_base']['real'],d['vs_sham']['delta']) for k in ['recent','lag'] for w,d in out[k].items()],flush=True)
def main():
    d,z=get('production','lag');q=d['q'].to_numpy();order=permutation(q,z)
    ix,group,training,weight,cut=pairs(d,z);use=np.repeat(training,group);source={}
    hold=ix[~use]
    masks={};cal={}
    for bank in ['recent','lag']:
        vv,graph=get('val',bank)
        masks[bank]=permutation(vv['q'].to_numpy(),graph);cal[bank]={}
    for tag in ['base','sham','real']:
        clf=seed_fit(design(d,z,ix[use],tag,order),d['target'].to_numpy()[ix[use]],group[training],weight[use])
        clf.save_model(str(WORK/(tag+'.txt')))
        source[tag]=clf.predict(design(d,z,hold,tag,order),num_threads=3)
        for bank in ['recent','lag']:
            va,graph=get('val',bank)
            for key,version in ([(tag,tag),('real_permuted','sham')] if tag=='real' else [(tag,tag)]):
                pr=clf.predict(design(va,graph,np.arange(len(va)),version,masks[bank]),num_threads=3)
                cal[bank][key]=pr.astype('f4')
        print('fit',tag,flush=True)
    for k,v in cal.items():np.savez(WORK/('scores-'+k+'.npz'),**v)
    out=dict(production_candidates=len(d),buyers=int(q.max()+1),training_groups=int(training.sum()),held_groups=int((~training).sum()),hold_start=cut,
             training_buyers=int(np.unique(q[ix[use]]).size),held_buyers=int(np.unique(q[hold]).size),
             matched_choices=pair_diagnostic(z[hold],source,group[~training],weight[~use]))
    print(out,flush=True);evaluate(out)
if __name__=='__main__':main()
