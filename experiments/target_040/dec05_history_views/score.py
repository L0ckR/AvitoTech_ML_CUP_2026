"""Re-score repeated listings once per buyer history, with count- and recency-matched controls."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from avito_ranker.data.flatten import read_flat, read_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.training.predict import predict

from .. import validation
from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import zscore
from ..fdx_pilot import blend, verify
from ..fdx_pilot.train import write_array

OUT=HOST/'dec05_history_views'
TAGS=('recent','engaged','matched_recent','matched_engaged')
WEIGHTS=(0., .1, .25, .5, 1.)


def index_histories(split):
    table=read_feeds(split)
    off,n=table['hist_off'].to_numpy(),table['H'].to_numpy()
    items,events=read_flat(split,'hist_item_id'),read_flat(split,'hist_event_type')
    rng=np.random.default_rng(128392)
    result={tag:[] for tag in TAGS}
    sizes=np.empty(len(n),'i8')
    for i,(start,count) in enumerate(zip(off,n,strict=True)):
        pos=np.arange(count)
        item=items[start:start+count].astype('i8')
        # Preserve all unknown IDs and the order of the retained historical events.
        item=np.where(item>0,item,-1-pos)
        kind=events[start:start+count]
        _,most_recent=np.unique(item,return_index=True)
        newest=np.sort(most_recent)
        priority=np.lexsort((pos,kind==1,item))
        keep=np.r_[True,np.diff(item[priority])!=0] if count else np.empty(0,bool)
        engaged=np.sort(priority[keep])
        bins=np.digitize(pos,[4,8,16,32,64,128])*32+kind.astype('i4')
        order=np.lexsort((rng.random(count),bins))
        avail=np.bincount(bins,minlength=256)
        rank=pos-np.repeat(np.cumsum(avail)-avail,avail)
        views=[newest,engaged]
        for selected in (newest,engaged):
            need=np.bincount(bins[selected],minlength=256)
            matched=np.sort(order[rank<need[bins[order]]])
            np.testing.assert_array_equal(np.bincount(bins[matched],minlength=256),need)
            views.append(matched)
        sizes[i]=len(newest)
        for tag,rows in zip(TAGS,views,strict=True):
            result[tag].append(start+rows)
    return {k:np.concatenate(v) for k,v in result.items()},sizes,dict(
        feeds=len(n),changed=int((n!=sizes).sum()),events=int(n.sum()),unique_events=int(sizes.sum()))


def forward(model,data,index,sizes,tag):
    src=data
    if tag!='raw':
        rows=torch.as_tensor(index[tag],device=data.device)
        shifted={k:getattr(data,k)[rows] for k in ('history_embedding_row','history_category','history_event_type','history_event_source')}
        src=replace(data,history_lengths=sizes,history_length=torch.as_tensor(sizes,device=data.device),
                    history_offset=torch.as_tensor(sizes.cumsum()-sizes,device=data.device),**shifted)
    return predict(model,src,max_candidates=8192,max_feeds=128,tf32=True)


def run(name):
    historical=name=='historical'
    parent=C/'fdx-pilot-all/fdx.pt' if historical else HOST/'dec04_native/panel-density160/covis/exam-adapted/swa.pt'
    state=torch.load(parent,map_location='cpu',weights_only=True)
    cfg=RankerConfig.from_dict(state['config'])
    bare=cfg.view if historical else InputView(tuple(k for k in cfg.view.columns if k.file.startswith('ctx_')))
    model=Ranker(cfg).cuda().eval()
    model.load_state_dict(state['model'])
    folder=OUT/name
    folder.mkdir(exist_ok=True,parents=True)
    def base(stage,n):
        path=HOST/'dec05_gradient/e125'/f'historical-{stage}.npy' if historical else (
            HOST/'dec04_native/panel-density160/covis/first-comparison'/f'strict_gradient-{stage}.npy')
        return zscore(np.load(path),n)
    report=dict(checkpoint=str(parent),datasets={},tuning={},waves={})
    for split in ('val','test'):
        index,sizes,report['datasets'][split]=index_histories(split)
        data=load_split(split,bare,'cuda',256)
        if not historical:attach(split,data,bare)
        f,off,n,g=layout(split)
        keys=np.column_stack((f['feed_id'].to_numpy()[g],read_flat(split,'cand_item_id')))
        if split=='val':
            frame=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),f,g,keys)
            scorer,report['official_scorer_sha256']=validation.organizer_scorer(C/'baseline.zip')
            t,u,ids=(f[k].to_numpy() for k in ('timestamp','user_id','feed_id'))
            late=t>validation.TUNE_END
            ut=read_feeds('test')['user_id'].to_numpy()
            excluded=np.union1d(ut[ut>0],u[late&(u>0)])
            early=(t>validation.FIT_END)&(t<=validation.TUNE_END)&~np.isin(u,excluded)
            trial=base('temporal',n)
            er=early[g]
            ne=n[early]
            y=frame['target'].to_numpy()
            raw=zscore(forward(model,data,index,sizes,'raw'),n)
            delta={}
            for tag in TAGS:
                delta[tag]=zscore(forward(model,data,index,sizes,tag),n)-raw
                grid={w:float(ndcg_per_feed((trial+w*delta[tag])[er],y[er],ne.cumsum()-ne,ne).mean()) for w in WEIGHTS}
                w=max(grid,key=grid.get)
                report['tuning'][tag]=dict(weight=w,early=grid[w],grid=grid)
            best=max(('recent','engaged'),key=lambda a:report['tuning'][a]['early'])
            w=report['tuning'][best]['weight']
            report.update(selected=best,weight=w,early_feeds=int(early.sum()))
            for stage,mask in [('oof',np.ones(len(n),bool)),('temporal',late)]:
                anchor=base(stage,n)
                outcomes={}
                for tag,arr in [('base',anchor),('selected',anchor+w*delta[best]),('matched',anchor+w*delta['matched_'+best])]:
                    per=ndcg_per_feed(arr,y,off,n)[mask]
                    result=scorer(frame.select('feed_id','target').with_columns(pl.Series('score',arr)).filter(mask[g]))['ndcg']
                    np.testing.assert_allclose(result,per.mean(),atol=1.e-10,rtol=0.)
                    outcomes[tag]=per
                    if tag=='selected':write_array(folder/f'{stage}.npy',arr)
                report['waves'][stage]={k:float(v.mean()) for k,v in outcomes.items()}
                for k in ('base','matched'):
                    report['waves'][stage]['versus_'+k]=blend.pair(outcomes['selected'],outcomes[k],u[mask],ids[mask])
            print(name,best,w,report['waves'],flush=True)
        elif w:
            change=zscore(forward(model,data,index,sizes,best),n)-zscore(forward(model,data,index,sizes,'raw'),n)
            scores=base('test',n)+w*change
            write_array(folder/'test.npy',scores)
            report['submission']=blend.serialize_submission(folder/'submission.parquet',scores,keys,blend.TEMPLATE)
        del data
        if split=='val' and not w:break
    (folder/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    for name in ('strict','historical'):run(name)
