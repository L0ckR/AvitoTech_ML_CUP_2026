"""Compare learning from new source slates with another pass on matched, previously seen slates."""
import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train as native
from avito_ranker.training.predict import predict

from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_ensemble.mixer import HOST
from ..dec04_native.train import CAP, HISTORY, MAX_FEEDS, SIZE_EDGES, POS_EDGES, DIST_EDGES, nuisance, source_loss
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array

OUT=HOST/'dec05_refresh'
RICH=HOST/'dec04_native/panel-density160/covis/exam-adapted'
SEED=710255


def pairs(table):
    with np.load(HOST/'dec04_shift/density.npz') as data:
        ids,p,ratio=data['ids'],data['prandom'],data['ratio']
    with np.load(HOST/'dec04_native/panel-density160.npz') as panel:
        used=panel['roster'][panel['adapted']]
        if len(used)!=160000 or not np.isin(ids,panel['roster']).all():raise ValueError('Different source panels')
    local=table[ids]
    sizes,ts,users=[local[k].to_numpy() for k in ('M','timestamp','user_id')]
    own=np.isin(ids,used)
    held_users=np.concatenate([read_feeds(s)['user_id'].to_numpy() for s in ('val','test')])
    if np.isin(users,held_users[held_users>0]).any():raise ValueError('Evaluation buyer in ranking sources')
    # Exact padded lengths give both arms identical batch sizes and optimizer steps.
    cell=(((sizes.astype('i8')-1)//16)*3+np.digitize(p,[.25,.8]))*4+np.digitize(ratio,[.15,.7,3.])
    cell=cell*4+np.digitize(ts,np.quantile(ts,[.25,.5,.75]))
    rng=np.random.default_rng(SEED)
    group=[]
    for k in np.unique(cell):
        a,b=[np.flatnonzero((cell==k)&(own==flag)) for flag in (True,False)]
        m=min(len(a),len(b))
        if m:group.append(np.column_stack((rng.choice(a,m,False),rng.choice(b,m,False))))
    both=np.concatenate(group)
    ix=rng.choice(len(both),24576,False)
    replay,fresh=both[ix].T
    src=np.sort(np.r_[replay,fresh])
    if len(np.unique(src))!=2*len(ix):raise ValueError('Repeated source feed')
    np.testing.assert_array_equal(cell[replay],cell[fresh])
    return ids[src],p[src],{k:np.searchsorted(src,v) for k,v in [('replay',replay),('fresh',fresh)]}


def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    OUT.mkdir(exist_ok=True,parents=True)
    meta=read_feeds('train')
    ids,prob,arms=pairs(meta)
    selection=json.loads((RICH/'teacher-choice.json').read_text())
    parent=RICH/(selection['checkpoint']+'.pt')
    state=torch.load(parent,map_location='cpu',weights_only=True)
    cfg=RankerConfig.from_dict(state['config'])
    bare=InputView(tuple(k for k in cfg.view.columns if k.file.startswith('ctx_')))
    dev=torch.device('cuda')
    data=compact_subset(meta,ids,bare,dev,HISTORY,scattered=True)
    attach('train',data,bare,ids)
    if data.view!=cfg.view:raise ValueError('Mismatched bounded features')
    model=Ranker(cfg).to(dev)
    model.load_state_dict(state['model'])
    # Preserve the frozen parent's estimate of relevance while fitting actual clicks.
    soft=torch.from_numpy(predict(model,data,max_candidates=CAP,max_feeds=MAX_FEEDS)).to(dev)
    data.set_domain_mix(prob)
    p=torch.from_numpy(prob).to(dev)
    edges=[torch.tensor(v,device=dev) for v in (SIZE_EDGES,POS_EDGES,DIST_EDGES)]
    recipe=native.TrainingRecipe.read(recipe_dir()/'student_wide.toml')
    rng=np.random.default_rng(SEED)
    # Use one physically identical sequence of padded batches for the paired slates.
    plan=data.plan_batches(arms['replay'],CAP,MAX_FEEDS,shuffle=True,rng=rng)
    inverse=np.full(len(ids),-1,'i8')
    inverse[arms['replay']]=np.arange(len(arms['replay']))
    index=[inverse[batch] for batch in plan]
    report=dict(parent=str(parent),parent_feeds=160000,feeds_per_arm=24576,steps=len(index),seed=SEED,
                strata='padded length, logging probability, test density, source time',arms={})
    for name,rows in arms.items():
        file=OUT/f'{name}.pt'
        report['arms'][name]=dict(candidates=int(data.feed_sizes[rows].sum()),
                                  unique_supervised_feeds=160000+(24576 if name=='fresh' else 0))
        if file.exists():continue
        torch.manual_seed(SEED)
        model.load_state_dict(state['model'])
        model.train()
        opt=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=.01)
        offset,fold=nuisance(meta,dict(roster=ids,prob=prob),rows)
        offset=torch.from_numpy(offset).to(dev);fold=torch.from_numpy(fold.astype('i8')).to(dev)
        for i,batch_index in enumerate(index):
            bid=rows[batch_index]
            b=data.gather(bid,with_positions=True)
            loss=source_loss(model,b,p,recipe,offset,fold,edges,soft)
            opt.param_groups[0]['lr']=5e-5*min(1.,(i+1)/25)*(.25+.75*(1+np.cos(np.pi*i/len(index)))/2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if (i%150)==0:print(name,i,len(index),float(loss.detach()),flush=True)
        pending=file.with_suffix('.pending')
        torch.save(model.state_dict(),pending)
        pending.replace(file)
    del data,soft
    torch.cuda.empty_cache()
    for split in ('val','test'):
        data=load_split(split,bare,dev,HISTORY)
        attach(split,data,bare)
        for arm in arms:
            model.load_state_dict(torch.load(OUT/f'{arm}.pt',map_location='cpu',weights_only=True))
            out=predict(model,data,max_candidates=CAP,max_feeds=MAX_FEEDS)
            if not np.isfinite(out).all():raise ValueError(f'Bad scores for {arm}')
            write_array(OUT/f'{arm}-{split}.npy',out)
        del data
    (OUT/'fit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run()
