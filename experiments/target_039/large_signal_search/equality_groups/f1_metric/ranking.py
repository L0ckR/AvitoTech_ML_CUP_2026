"""Transfer metric learning to history and competitor similarities in complete randomized feeds."""
import json
import numpy as np
import polars as pl
import torch
from .prepare import HERE,WORK
from .train import Metric
from ...market.graph import RAW_VAL,embeddings
from ...recovered_query.model import lookup
from ...personal_matrix.evaluate import BASE
from ..rank import logits
from ....learner.fit import TUNE_END
from ....position_permutation.refit.evaluate import official_scorer
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg


def transform(raw):
    """Encode every row of this split once. Concatenation gives the exact mean two-seed dot product."""
    nets=[]
    for seed in (42,666):
        net=Metric();net.load_state_dict(torch.load(WORK/f'metric-{seed}.pt',weights_only=True));net.eval();nets.append(net)
    torch.set_num_threads(3)
    outputs=np.memmap(WORK/'val-enc.f16',mode='w+',dtype=np.float16,shape=raw.shape)
    with torch.inference_mode():
        for a in range(0,len(raw),8192):
            z=torch.tensor(np.array(raw[a:a+8192],dtype=np.float32));z=torch.nn.functional.normalize(z,dim=1)
            outputs[a:a+len(z)]=(torch.cat([n.encode(z) for n in nets],dim=1)/np.sqrt(2)).numpy()
    outputs.flush()
    return outputs


def summary(q,cat,h,hcat,score):
    n=len(q);out=np.zeros((n,18),'f4')
    if len(h):
        sim=q@h.T; valid=hcat[None,:]==cat[:,None]
        ref=np.exp2(-np.arange(len(h),dtype='f4')/18)
        out[:,0]=sim.max(1);out[:,1]=np.max(sim[:,:12],axis=1)
        out[:,2]=np.where(valid,sim,-1).max(1)
        out[:,3]=np.where(valid[:,:16],sim[:,:16],-1).max(1)
        out[:,4]=((sim*valid)@ref)/(valid@ref).clip(.001)
        near=np.argmax(np.where(valid,sim,-1),axis=1)
        out[:,5]=np.where(valid.any(1),1/np.sqrt(1+near),0)
        out[:,6]=np.min(np.partition(sim,-min(3,len(h)),axis=1)[:,-min(3,len(h)):],axis=1)
        out[:,7]=sim[:,0]
        weights=np.exp(np.clip(8*(sim-out[:,0,None]),-25,0))*ref
        out[:,8]=(sim*weights).sum(1)/weights.sum(1).clip(1e-6)
    sim=q@q.T;np.fill_diagonal(sim,-2)
    same=cat[:,None]==cat[None,:];np.fill_diagonal(same,False)
    neighbors=np.argmax(np.where(same,sim,-2),axis=1); has=same.any(1)
    out[:,9]=np.maximum(-1,sim.max(1));out[:,10]=np.where(has,sim[np.arange(n),neighbors],-1)
    out[:,11]=np.where(has,score-score[neighbors],0)
    weights=np.exp(np.clip(10*(sim-out[:,10,None]),-25,0))*same
    out[:,12]=(weights@score)/weights.sum(1).clip(.001)
    out[:,13]=np.where(same,sim,-2).max(1)-sim.max(1)
    top=np.argpartition(-sim,min(3,n-1),axis=1)[:,:min(n-1,3)]
    out[:,14]=sim[np.arange(n)[:,None],top].mean(1)
    out[:,15]=score[top].mean(1)
    out[:,16]=np.log1p((same & (sim>out[:,10,None]-.07)).sum(1))
    out[:,17]=np.where((out[:,2]>-1)&(out[:,10]>-1),out[:,2]-out[:,10],0)
    return out


def score_arrays():
    raw=embeddings(RAW_VAL); encoded=transform(raw)
    val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('feed_id','item_id','item_id__embedding_idx','category_id','history__item_id','history__category_id','history__item_id__embedding_idx').sort('feed_id').collect()
    with np.load(BASE) as zz:rk=zz['ranks'];items=zz['item']
    rawf=[];learn=[]; start=0
    for r in val.iter_rows(named=True):
        ids=np.asarray(r['item_id']);o=np.argsort(ids);iq=np.asarray(r['item_id__embedding_idx'])[o];cat=np.asarray(r['category_id'])[o]
        hx=np.asarray(r['history__item_id__embedding_idx'],int);hid=np.asarray(r['history__item_id'],int);hc=np.asarray(r['history__category_id'])
        _,ii=np.unique(hid,return_index=True);ii=np.sort(ii[(hid[ii]>0)&(hx[ii]>=0)])[:128]
        ih=hx[ii];hcat=hc[ii];n=len(o);qrank=(rk[start:start+n]-.5)/n
        np.testing.assert_array_equal(ids[o],items[start:start+n]); start+=n
        rawf.append(summary(lookup(raw,iq),cat,lookup(raw,ih),hcat,qrank))
        cq=encoded[iq.clip(0)].astype('f4');cq[iq<0]=0
        learn.append(summary(cq,cat,encoded[ih].astype('f4'),hcat,qrank))
    np.savez(WORK/'rank-features.npz',raw=np.vstack(rawf),true=np.vstack(learn))


def evaluate():
    with np.load(BASE) as p:base={k:p[k] for k in ['feed','item','ranks','size','y','t','held','fit','anchor','percentile']}
    with np.load(WORK/'rank-features.npz') as p:raw=p['raw'];tr=p['true']
    common=np.column_stack((base['percentile'],np.log1p(base['size']))).astype('f4')
    estimators={'raw':np.column_stack((common,raw)),'metric':np.column_stack((common,tr)),
       'both':np.column_stack((common,raw,tr)), 'raw_history_only':np.column_stack((common,raw[:,:9])),
       'metric_history_only':np.column_stack((common,tr[:,:9]))}
    scores={'incumbent':base['ranks']}
    for k,x in estimators.items():
        v=logits(base,x,True)
        scores[k]=ordinal(base['feed'],base['item'],v)
    # Also fit only incremental relational features with fixed, unchanged deployed logits.
    ix=np.arange(18);diff=tr-raw
    from ..local_fields.isolate import fit
    delta=fit(np.column_stack((diff,diff*np.tanh(base['anchor'])[:,None])),base)
    scores['isolated']=ordinal(base['feed'],base['item'],base['anchor']+delta)
    scores['standalone_raw']=ordinal(base['feed'],base['item'],raw[:,2])
    scores['standalone_metric']=ordinal(base['feed'],base['item'],tr[:,2])
    # This is an explicitly large intervention, sensitive to whether the unchanged head exaggerates redundancy.
    scores['half_metric']=ordinal(base['feed'],base['item'],scores['standalone_metric']+base['ranks'])
    scores['half_raw']=ordinal(base['feed'],base['item'],scores['standalone_raw']+base['ranks'])
    out={}
    for w,mask in [('early',base['held']&(base['t']<=TUNE_END)),('late',base['held']&(base['t']>TUNE_END))]:
        f,y=base['feed'][mask],base['y'][mask]; subset=pl.DataFrame({'feed_id':f,'target':y});means={};n={}
        for name,v in scores.items():
            _,s=per_feed_ndcg(f,y,v[mask]);means[name]=float(s.mean())
            m=official_scorer()(subset.with_columns(pl.Series('score',v[mask])))
            np.testing.assert_allclose(means[name],m['ndcg'],atol=1e-12,rtol=0)
            n[name]=int(((v[mask]==base['size'][mask])&(base['ranks'][mask]!=base['size'][mask])).sum())
        out[w]=dict(ndcg=means,top_changes=n,added_to_raw=means['both']-means['raw'],added_to_incumbent=means['both']-means['incumbent'],
             isolated_delta=means['isolated']-means['incumbent'],half_metric_minus_half_raw=means['half_metric']-means['half_raw'])
    (HERE/'ranking.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)


if __name__=='__main__':score_arrays();evaluate()
