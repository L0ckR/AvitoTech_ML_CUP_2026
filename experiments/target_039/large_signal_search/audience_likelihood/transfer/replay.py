"""Independent raw-parquet/NumPy forward replay for the two conditional audience encoders."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.special import expit

from ...sequential_transducer.data import vectors
from ...sequential_transducer.stage import inventory

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-audience-transfer')
CONTEXT=Path('/tmp/avito-audience-likelihood')
TRAJ=Path('/tmp/avito-supervised-item-identity/trajectory-choice')
TAGS=('val','late-same','late-diff','late-same-near','late-diff-near')
ARMS=('real','adapt_from_real')
SEED=905231


def load(p,key):return np.load(p/(key+'.npy'),mmap_mode='r')


def norm(x):
    y=x.astype('f4');mag=np.sqrt((y*y).sum(axis=1,keepdims=True))
    return y/np.maximum(mag,np.float32(1e-12))


def projection(v,mu,W):
    pred=np.rint(127*norm((norm(v)-mu)@W)).astype('i1')
    pred[~np.any(v,axis=1)]=0
    return pred


def state(h,offsets,bank,mu,w,cache=None,fused=False):
    agg=np.zeros(32,'f4');seen=set()
    for j,(i,k) in enumerate(zip(h[:12],offsets[:12])):
        if i<=0 or k<0 or i in seen:continue
        v=projection(bank[k:k+1],mu,w)[0] if cache is None else cache[k]
        if not v.any():continue
        seen.add(i);q=np.float32(1)/(np.float32(1)+np.float32(j)*np.float32(.18))
        if fused:agg=(np.float64(q)*v.astype('f8')+agg.astype('f8')).astype('f4')
        else:agg+=q*v
    if len(seen)<2:return np.zeros(32,'i1')
    mag=np.float32(0.)
    for f in agg:mag=np.float32(float(mag)+float(f)*float(f)) if fused else np.float32(mag+f*f)
    a=agg*(np.float32(127.)/np.sqrt(mag))
    return (np.sign(a)*np.floor(np.abs(a)+.5)).clip(-127,127).astype('i1')


def encoder(x,weights,name):
    p={k[len(name)+1:]:v for k,v in weights.items() if k.startswith(name+'.')}
    raw=norm(x) if name=='history' else np.column_stack((norm(x[:,:128]),norm(x[:,128:])))
    linear=raw@p['layer.0.weight'].T+p['layer.0.bias'];mu=linear.mean(1,keepdims=True)
    a=linear-mu;std=np.sqrt((a*a).mean(1,keepdims=True)+np.float32(1e-5))
    v=(a/std)*p['layer.1.weight']+p['layer.1.bias']
    return norm(raw@p['direct.weight'].T+(v*expit(v))@p['layer.3.weight'].T+p['layer.3.bias'])


def prediction(h,j,w,mean):
    return (8*((encoder(h,w,'history')-mean)*encoder(j,w,'item')).sum(1)*((h!=0).any(1)&(j!=0).any(1))).astype('f4')


def raw(split,feeds):
    z=(pl.scan_parquet(list(inventory(split).values())).select('feed_id','timestamp','user_id','history__item_id','history__item_id__embedding_idx','item_id','item_id__embedding_idx')
       .filter(pl.col('feed_id').is_in(pl.Series(sorted(feeds),dtype=pl.Int32).implode())).collect())
    assert z['feed_id'].n_unique()==len(z)==len(feeds)
    return {a[0]:a[1:] for a in z.iter_rows()}


def main():
    ck={}
    for a in ARMS:
        p=torch.load(WORK/(a+'.pt'),weights_only=True,map_location='cpu');ck[a]=({k:v.numpy() for k,v in p['model'].items()},p['mean'].numpy())
    banks={sp:vectors(sp) for sp in ('train','val')};parts=np.load(CONTEXT/'pca.npz');mu,w=parts['im'],parts['ia']
    rng=np.random.default_rng(SEED);selected={};by_split={'train':set(),'val':set()}
    for name in TAGS:
        z=TRAJ/name;saved=load(WORK,name+'-real');n=len(saved);miss=np.flatnonzero(saved==0);rows=rng.choice(n,44,replace=False)
        rows=np.unique(np.r_[rows,rng.choice(miss,min(4,len(miss)),replace=False)])
        selected[name]=rows;by_split['val' if name=='val' else 'train'].update(load(z,'feed')[rows])
    records={s:raw(s,by_split[s]) for s in by_split}
    max_item=0;max_context=0;nmiss=0;rows_total=0;report={}
    computed_coordinates={s:load(CONTEXT,s+'-item') for s in ('val','train')}
    cpu_models={}
    from .model import Model
    torch.set_num_threads(1)
    for a in ARMS:
        net=Model();weights,mean=ck[a]
        net.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()});cpu_models[a]=net.eval()
    for tag,ix in selected.items():
        split='val' if tag=='val' else 'train';z=TRAJ/tag;bank=banks[split];item=load(z,'item')[ix];feed=load(z,'feed')[ix];ctx=load(z,'ctx')[ix]
        h=[];hf=[];hc=[];items=[];pc=[]
        for iid,ff in zip(item,feed):
            rr=records[split][int(ff)];p=rr[3];h.append(state(rr[2],p,bank,mu,w))
            hf.append(state(rr[2],p,bank,mu,w,fused=True));hc.append(state(rr[2],p,bank,mu,w,cache=computed_coordinates[split],fused=True))
            pos=rr[4].index(iid);row=rr[5][pos];v=bank[row] if row>=0 else np.zeros(128,'i1')
            items.append(v);pc.append(projection(v[None],mu,w)[0])
        h=np.asarray(h);hf=np.asarray(hf);hc=np.asarray(hc);items=np.asarray(items);pc=np.asarray(pc)
        staged_h=load(WORK,tag+'-real-context')[ctx];staged_pc=load(WORK,tag+'-item-pc')[ix]
        np.testing.assert_array_equal(items,load(z,'cvec')[ix])
        e1=int(np.abs(pc.astype('i2')-staged_pc).max());e2=int(np.abs(h.astype('i2')-staged_h).max());max_item=max(max_item,e1);max_context=max(max_context,e2)
        j=np.column_stack((items,pc));j0=np.column_stack((items,staged_pc));mask=(~h.any(1)|~j.any(1))
        nmiss+=int(mask.sum());rows_total+=len(ix);result={}
        for a,(wts,mean) in ck.items():
            target=load(WORK,tag+'-'+a)[ix];replay=prediction(h,j,wts,mean);fixed=prediction(staged_h,j0,wts,mean)
            diff=abs(target-replay);fixed_diff=abs(target-fixed);assert not np.any(target[mask])
            net=cpu_models[a];h0=torch.from_numpy(staged_h);j0t=torch.from_numpy(j0)
            with torch.no_grad():
                exact=(8*((net.buyer(h0)-torch.from_numpy(mean))*net.listing(j0t)).sum(1)*torch.from_numpy(~mask)).numpy()
            torch_err=float(abs(fixed-exact).max());assert torch_err<3e-6
            strict_err=float(abs(target-fixed).max());assert strict_err<3e-5
            old_path=WORK/'tf32'/(tag+'-'+a+'.npy')
            old=np.load(old_path,mmap_mode='r')[ix]
            old_err=float(abs(old-fixed).max())
            result[a]=dict(numpy_cpu_torch_fp32_max_abs_error=torch_err,official_strict_rerun_max_error=strict_err,previous_tf32_export_vs_numpy_max_error=old_err,
                           raw_fused_accumulator_error=float(abs(prediction(hf,j,wts,mean)-target).max()),
                           raw_max_absolute_error=float(diff.max()),raw_mean_absolute_error=float(diff.mean()),
                           stored_input_max_absolute_error=float(fixed_diff.max()),stored_input_mean_absolute_error=float(fixed_diff.mean()),
                           stored_input_count_beyond_2e_5=int((fixed_diff>2e-5).sum()),stored_input_count_beyond_2e_3=int((fixed_diff>2e-3).sum()))
        report[tag]=dict(rows=len(ix),distinct_feeds=len(np.unique(feed)),missing=len(np.flatnonzero(mask)),item_pc_error=e1,history_pc_error=e2,raw_fused_pc_error=int(abs(hf.astype('i2')-staged_h).max()),cached_embedding_fused_pc_error=int(abs(hc.astype('i2')-staged_h).max()),scores=result)
    symmetry={}
    with np.load(WORK/'hold.npz') as held:
        n=len(held['item']);ix=rng.choice(n,96,replace=False)
        d=load(CONTEXT,'event-state')[held['d_event'][ix]];e=load(CONTEXT,'donor-state')[held['e_doc'][ix]]
        target,ref=[np.column_stack((banks['train'][held[k][ix]],held[pc][ix])) for k,pc in [('iidx','ivec'),('refidx','refvec')]]
    for a,(wts,mean) in ck.items():
        u,v,iii,kk=encoder(d,wts,'history'),encoder(e,wts,'history'),encoder(target,wts,'item'),encoder(ref,wts,'item')
        def contrast(u,v,j,k):return 8*((u-v)*(j-k)).sum(1)
        orig=contrast(u,v,iii,kk);buyer=contrast(v,u,iii,kk);listing=contrast(u,v,kk,iii);both=contrast(v,u,kk,iii)
        computed=(prediction(d,target,wts,mean)-prediction(e,target,wts,mean))-(prediction(d,ref,wts,mean)-prediction(e,ref,wts,mean))
        checks=dict(negating_buyer=float(abs(buyer+orig).max()),negating_listing=float(abs(listing+orig).max()),
                    swapping_both=float(abs(both-orig).max()),four_output_scores_max_error=float(abs(computed-orig).max()))
        assert max(checks.values())<1e-5;symmetry[a]=checks
    r=dict(seed=SEED,rows=rows_total,unique_raw_feeds={s:len(v) for s,v in records.items()},rows_missing_features=nmiss,
      per_set=report,max_raw_history_coordinate_difference=max_context,max_raw_item_coordinate_difference=max_item,
      held_symmetry_rows=len(ix),check_symmetry=symmetry,checkpoint_sha256={a:hashlib.sha256((WORK/(a+'.pt')).read_bytes()).hexdigest() for a in ARMS},
      saved_inference_tf32_enabled=False,prior_tf32_files_in=str(WORK/'tf32'))
    tmp=HERE/'audit.partial.json';tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(HERE/'audit.json');print(r,flush=True)


if __name__=='__main__':main()
