"""Train two fixed listwise click heads on historical labeled slates and compare them on external waves."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from . import export as ex, probe_data as inputs

WEIGHTS = ex.HERE / 'probe-weights.json'
RESULT = ex.HERE / 'probe-results.json'
# Constants, model family, source shards and both controls are fixed before accessing validation labels.
DOSE = 1 / 16
REG = np.array([0.03] * 8 + [0.001], dtype='f8')
SHUFFLE_SEED = 63921
MIN_SCALE = 0.05
BASELINE_SHA = 'bfa07916940080a179eecd70969f22048d3b8f9ab61db4c98c36bdf895f1754e'


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grouped_center(raw, offsets):
    sizes=np.diff(offsets)
    return raw - np.repeat(np.add.reduceat(raw,offsets[:-1],axis=0)/sizes[:,None],sizes,axis=0)


def rms_by_feed(x, offsets):
    sizes=np.diff(offsets)
    return np.sqrt((np.add.reduceat(x*x,offsets[:-1],axis=0)/sizes[:,None]).mean(axis=0))


def rotation(order, feeds, items, offsets):
    """Derange rows as a whole in each feed using an item-keyed order, identical across different storage orders."""
    dest=np.empty_like(order)
    for f,a,b in zip(feeds,offsets[:-1],offsets[1:]):
        ids=np.argsort(items[a:b],kind='stable')+a
        if b-a<2:
            dest[a:b]=order[a:b]
            continue
        amount=int(np.random.default_rng([SHUFFLE_SEED,int(f)]).integers(1,b-a))
        dest[ids]=order[np.roll(ids,amount)]
    return dest


def observed(receipt):
    blocked=inputs.excluded_buyers()
    if inputs.sha(blocked)!=receipt['blocked_ids_sha']:raise ValueError('Official buyer exclusion changed')
    sizes=[]; ids=[]; feeds=[]; xs=[]; ps=[]; ys=[]; checks={}
    for k in ex.PILOT:
        uid,t,fd,sz,off,i,pos,y=[ex.arr('train',k,n) for n in ('uid','timestamp','feed','size','offset','iid','pos','target')]
        raw=inputs.read('train',k,receipt)
        totals=np.add.reduceat(y,off[:-1])
        use=(uid>0)&~np.isin(uid,blocked)&(totals>0)
        row=np.repeat(use,sz)
        assert not np.intersect1d(blocked,uid[use]).size and np.isin(y,[0,1]).all()
        earliest=min(v['min_ts'] for key,v in receipt['shards'].items() if key.startswith('val'))
        if t[use].max()>=earliest:raise ValueError('Training click lags official input')
        sizes.append(sz[use]);feeds.append(fd[use]);xs.append(raw[row]);ids.append(i[row]);ys.append(y[row]);ps.append(pos[row]);
        checks[str(k)]={'all_feeds':len(fd),'used_feeds':int(use.sum()),'used_rows':int(row.sum()),'positives':int(y[row].sum()),
                        'blocked_official_feeds':int(np.isin(uid,blocked).sum()),'anonymous_feeds':int((uid==0).sum()),
                        'empty_target_feeds':int((totals==0).sum()),'min_ts':int(t[use].min()),'max_ts':int(t[use].max()),
                        'used_labels_sha':inputs.sha(y[row]),'used_position_sha':inputs.sha(pos[row]),
                        'used_keys_sha':inputs.sha(np.column_stack((np.repeat(fd[use],sz[use]),i[row])))}
    fd=np.concatenate(feeds); off=np.r_[0,np.cumsum(np.concatenate(sizes),dtype='i8')]
    assert len(np.unique(fd))==len(fd)
    return fd,off,np.concatenate(ids),np.concatenate(xs),np.concatenate(ps),np.concatenate(ys).astype('f8'),checks


def fit_head(x,y,offsets):
    sizes=np.diff(offsets); starts=offsets[:-1]
    positive=y/np.repeat(np.add.reduceat(y,starts),sizes)
    def objective(w):
        pred=x@w
        maxima=np.maximum.reduceat(pred,starts)
        exp=np.exp(pred-np.repeat(maxima,sizes));den=np.add.reduceat(exp,starts)
        loss=(maxima+np.log(den)-np.add.reduceat(pred*positive,starts)).mean()+0.5*np.sum(REG*w*w)
        gradient=(x.T @ (exp/np.repeat(den,sizes)-positive))/len(starts)+REG*w
        return loss,gradient
    result=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':150,'gtol':2e-7,'ftol':1e-13})
    if not result.success or max(abs(result.jac))>1e-5:raise RuntimeError(result.message)
    return {'coef':result.x.tolist(),'loss':float(result.fun),'gradient_max':float(np.abs(result.jac).max()),'steps':result.nit}


def fit():
    card=json.loads(inputs.RECEIPT.read_text())
    feed,off,items,raw,pos,y,used=observed(card)
    # Logged presentation order is a source-only nuisance; the official readout uses no candidate positions.
    x=grouped_center(np.column_stack((np.log1p(raw.astype('f8')),-np.log1p(pos.astype('f8')))),off)
    sd=np.maximum(MIN_SCALE,rms_by_feed(x,off));x/=sd
    true=fit_head(x,y,off)
    scale=max(MIN_SCALE,float(rms_by_feed((x[:,:8]@np.array(true['coef'][:8]))[:,None],off)[0]))
    perm=rotation(np.arange(len(x)),feed,items,off)
    if np.any(perm==np.arange(len(x))):raise ValueError('Sham control has a fixed candidate')
    x[:,:8]=x[perm,:8]
    sham=fit_head(x,y,off)
    card={'source':used,'fields':list(ex.FIELDS),'dose':DOSE,'ridge':REG.tolist(),'min_scale':MIN_SCALE,
          'train_sd':sd.tolist(),'readout_scale':scale,'train_feeds':len(feed),'train_rows':len(y),
          'train_clicks':int(y.sum()),'candidate_permutation_sha':inputs.sha(perm),'rotation_seed':SHUFFLE_SEED,
          'real':true,'sham':sham,'issued_sha':BASELINE_SHA,'input_card_sha':file_sha(inputs.RECEIPT),'code_sha':file_sha(__file__)}
    ex.atomic_json(WEIGHTS,card)
    print('fitted',len(feed),len(y),card['real'],card['sham'],flush=True)


def validate():
    from .. import evaluate as ev
    from ..collab_input.release_comparison import compare as release
    weights=json.loads(WEIGHTS.read_text());receipt=json.loads(inputs.RECEIPT.read_text())
    if (weights['issued_sha']!=release.BASE_FILE_SHA or weights['input_card_sha']!=file_sha(inputs.RECEIPT)
        or weights['code_sha']!=file_sha(__file__) or weights['dose']!=DOSE or ev.sha(ev.DATA)!=ev.DATA_SHA):
        raise ValueError('Frozen source, code, validation or issued file changed')
    names=[];iids=[];blocks=[]
    for k in sorted(ex.inventory('val')):
        f,sz,i=[ex.arr('val',k,n) for n in ('feed','size','iid')]
        names.append(np.repeat(f,sz));iids.append(i);blocks.append(inputs.read('val',k,receipt))
    feed=np.concatenate(names);items=np.concatenate(iids);order=np.lexsort((items,feed));feed=feed[order];items=items[order]
    x=np.log1p(np.concatenate(blocks)[order].astype('f8'));del blocks
    with np.load(ev.DATA) as packed:d=dict(packed)
    ev.validate_groups(d);np.testing.assert_array_equal(feed,d['f']);np.testing.assert_array_equal(items,d['i'])
    off=d['off'];x=grouped_center(x,off)/np.array(weights['train_sd'][:8]);perm=rotation(np.arange(len(items)),feed[off[:-1]],items,off)
    dose=weights['dose']; scale=weights['readout_scale']
    rd={k:x@np.array(weights[k]['coef'][:8])/scale for k in ('real','sham')}
    keys=pl.DataFrame(dict(feed_id=feed,item_id=items))
    parent=ev.parent_validation(d,json.loads((ev.kernel.HERE/'submission.json').read_text()))
    official_base,base_card=release.load_release(release.BASE_MODEL,release.BASE_STEP,keys,parent,ev.standardized(parent,off),off)
    base=ev.standardized(official_base,off)
    values={'issued':official_base,'real':((1-dose)*base+dose*rd['real']).astype('f4'),
            'sham':((1-dose)*base+dose*rd['sham'][perm]).astype('f4'),
            'real_weights_deranged':((1-dose)*base+dose*rd['real'][perm]).astype('f4')}
    assert all(np.isfinite(v).all() for v in values.values())
    judge=ev.official_scorer();waves={}
    for wave in ('early','late'):
        mask=np.repeat(d[wave],np.diff(off));f,i,y=(d[k][mask] for k in ('f','i','y'))
        stats={k:ev.assess(v[mask],f,i,y,judge) for k,v in values.items()}
        np.testing.assert_allclose(stats['issued']['summary']['ndcg'],base_card['waves'][wave]['selected_ndcg'],atol=1e-12,rtol=0)
        pairs=(('real','issued'),('sham','issued'),('real','sham'),('real_weights_deranged','issued'))
        waves[wave]={'feeds':int(d[wave].sum()),'candidates':len(y),'positives':int(y.sum()),
                     'ndcg':{k:g['summary']['ndcg'] for k,g in stats.items()},
                     'comparisons':{a+'_vs_'+b:ev.compare(stats[a],stats[b],y) for a,b in pairs}}
        print(wave,waves[wave]['ndcg'],flush=True)
    report={'weights_sha':file_sha(WEIGHTS),'data_sha':ev.DATA_SHA,'issued_sha':weights['issued_sha'],
            'base_logit_sha':base_card['input_sha256'],'base_weight':base_card['selected_weight'],
            'pred_sha':{k:inputs.sha(v) for k,v in values.items()},'waves':waves}
    ex.atomic_json(RESULT,report)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument('mode',choices=('fit','evaluate'))
    mode=arg.parse_args().mode
    if mode=='fit':fit()
    else:validate()
