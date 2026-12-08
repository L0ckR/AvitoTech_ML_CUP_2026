"""Rescore competitors inside each category using their shared, category-conditioned history."""
import json
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import polars as pl
import torch

from avito_ranker.data.loader import load_split
from avito_ranker.model import Checkpoint, build_ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.predict import predict

from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..fdx_pilot import verify, blend

OUT=HOST/'dec04_native/category-crop'
SOURCE=C/'fdx-pilot-all'


def crop(data,keep):
    cat=data.candidate_category.numpy()
    hcat=data.history_category.numpy()
    hstart=data.history_offset.numpy()
    parent=[]; cindex=[]; hindex=[]; sizes=[]; hl=[]
    for f in keep:
        m=data.feed_sizes[f]
        ix=np.arange(data.candidate_offsets[f],data.candidate_offsets[f]+m)
        hh=np.arange(hstart[f],hstart[f]+min(256,data.history_lengths[f]))
        values,num=np.unique(cat[ix],return_counts=True)
        for k in values[(num>=4)&(num<m)]:
            group=ix[cat[ix]==k]
            # Keep the latest session context plus up to 64 earlier events from this category.
            same=hh[hcat[hh]==k]
            events=np.union1d(hh[:8],same[:64]) if len(same)>=3 else hh[:32]
            parent.append(f);sizes.append(len(group));hl.append(len(events))
            cindex.append(group);hindex.append(events if len(events) else [0])
    parent=np.asarray(parent,dtype='i8');sizes=np.asarray(sizes,dtype='i8');hl=np.asarray(hl,dtype='i8')
    cindex=np.concatenate(cindex);hindex=np.concatenate(hindex)
    co=np.cumsum(sizes)-sizes; nh=hl.clip(min=1);ho=np.cumsum(nh)-nh
    array=lambda v:torch.as_tensor(v,dtype=torch.long)
    view=replace(data,feed_sizes=sizes,history_lengths=hl,candidate_offsets=co,user_ids=data.user_ids[parent],
                 targets=None,feed_size=array(sizes),history_length=array(hl),candidate_offset=array(co),history_offset=array(ho),
                 user_embedding=data.user_embedding[parent],is_anonymous=data.is_anonymous[parent],candidate_target=None,
                 candidate_position=None,candidate_category=data.candidate_category[cindex],inputs=data.inputs[cindex],
                 candidate_numeric=data.candidate_numeric[cindex],candidate_embedding_row=data.candidate_embedding_row[cindex],
                 history_embedding_row=data.history_embedding_row[hindex],history_category=data.history_category[hindex],
                 history_event_type=data.history_event_type[hindex],history_event_source=data.history_event_source[hindex])
    return view,cindex


def counterfactual(data,model,base,feeds):
    group,ix=crop(data,feeds)
    raw=predict(model,group,max_candidates=4096,max_feeds=96)
    count=group.feed_sizes
    g=np.repeat(np.arange(len(count)),count)
    # A conditional permutation preserves the observed category score distribution and every
    # cross-category threshold; the network may change only which listing occupies each slot.
    order=np.lexsort((ix,-raw,g));orig=np.lexsort((ix,-base[ix],g))
    out=base.copy()
    out[ix[order]]=base[ix[orig]]
    print('number of groups',len(count),'candidates rescored',len(ix),flush=True)
    return out


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    raw=torch.load(SOURCE/'fdx.pt',map_location='cpu',weights_only=True)
    cp=Checkpoint(RankerConfig.from_dict(raw['config']),raw['model'])
    model=build_ranker(cp)
    v=load_split('val',cp.config.view,'cpu',raw['max_history'])
    frame,off,n,g=layout('val');ts=frame['timestamp'].to_numpy()
    early=(ts>validation.FIT_END)&(ts<=validation.TUNE_END)
    late=ts>validation.TUNE_END
    y=v.targets
    base=np.load(SOURCE/'fdx-val.npy')
    early_scores=counterfactual(v,model,base,np.flatnonzero(early))
    en=n[early];er=early[g]
    grid={}
    for weight in (0.,.10,.25,.5,1.):
        x=(1-weight)*base[er]+weight*early_scores[er]
        grid[weight]=float(ndcg_per_feed(x,y[er],en.cumsum()-en,en).mean())
    selected=max(grid,key=grid.get)
    result={'parent':'fdx-pilot-all/fdx.pt','early_curve':grid,'selected':selected}
    print(result,flush=True)
    if selected:
        # Fill later and earlier feeds with the same already frozen policy.
        remaining=counterfactual(v,model,base,np.flatnonzero(~early))
        remaining[er]=early_scores[er]
        pred=(1-selected)*base+selected*remaining
        ref=ndcg_per_feed(base,y,off,n);by=ndcg_per_feed(pred,y,off,n)
        del v
        keys=np.column_stack([frame['feed_id'].to_numpy()[g],np.load(blend.FLAT/'val/cand_item_id.npy')])
        lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),frame,g,keys)
        official,result['signature']=validation.organizer_scorer(C/'baseline.zip')
        scores=lab.select('feed_id','target').with_columns(pl.Series('score',pred))
        masks={'all':np.full(len(n),True),'early':early,'late':late}
        result['metrics']={k:float(official(scores.filter(mask[g]))['ndcg']) for k,mask in masks.items()}
        result['paired']={k:blend.pair(by[m],ref[m],frame['user_id'].to_numpy()[m],frame['feed_id'].to_numpy()[m]) for k,m in masks.items()}
        np.save(OUT/'source-val.npy',pred)
        test=load_split('test',cp.config.view,'cpu',raw['max_history'])
        base=np.load(SOURCE/'fdx-test.npy')
        pred=(1-selected)*base+selected*counterfactual(test,model,base,np.arange(test.n_feeds))
        np.save(OUT/'source-test.npy',pred)
        t,_,_,tg=layout('test')
        keys=np.column_stack([t['feed_id'].to_numpy()[tg],np.load(blend.FLAT/'test/cand_item_id.npy')])
        result['file']=blend.serialize_submission(OUT/'submission.parquet',pred,keys,blend.TEMPLATE)
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
