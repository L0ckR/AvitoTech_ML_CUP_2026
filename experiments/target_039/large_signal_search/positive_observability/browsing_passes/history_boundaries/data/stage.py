"""Identify exact adjacent historical actions whose positive impressions are known."""
from pathlib import Path

import numpy as np
import polars as pl

from ....data.stage import WORK as SOURCE, load_shard, write
from ...data.pairs import name, save
from .....sequential_transducer.stage import inventory


WORK = Path('/tmp/avito-observed-history-boundaries')
HERE = Path(__file__).resolve().parent
PRIOR = 32


def menu_info(d, roster, s0, s1, s2):
    for k, g in enumerate((s0, s1, s2)):
        d[f'g{k}'] = g.astype('i4')
        d[f's{k}'] = roster['f'][g]
        d[f't{k}'] = roster['time'][g]
        shard = np.searchsorted(roster['starts'][1:], g, side='right')
        d[f'part{k}'] = shard.astype('i2')
        d[f'menu{k}'] = (g-roster['starts'][shard]).astype('i4')
    np.testing.assert_array_equal(roster['uid'][s0], d['uid'])
    np.testing.assert_array_equal(roster['uid'][s1], d['uid'])
    np.testing.assert_array_equal(roster['uid'][s2], d['uid'])


def make_pairs(r, ctx):
    raw = np.load(SOURCE/'recovered-zeros'/'occurrences.npy')
    g = r['starts'][raw[:,0]] + raw[:,1]
    left = np.flatnonzero((raw[:,7]==1) & (raw[:,12]==0))
    right = np.flatnonzero((raw[:,7]==1) & (raw[:,12]==ctx[g,4]-1))
    mid, ia, ib = np.intersect1d(r['succ'][g[left]], g[right], return_indices=True)
    assert len(np.unique(r['succ'][g[left]])) == len(left) and len(np.unique(g[right])) == len(right)
    a,b = raw[left[ia]],raw[right[ib]]
    p = {'uid':a[:,3], 'split':np.where(a[:,16]==b[:,16], a[:,16], 0).astype('i1'),
         'strict':(a[:,15]==1)&(b[:,15]==1),'strict_left':a[:,15]==1,'strict_right':b[:,15]==1}
    menu_info(p,r,g[left[ia]],mid,r['succ'][mid])
    assert np.all((p['t0']<p['t1'])&(p['t1']<p['t2']))
    for prefix,z in [('left',a),('right',b)]:
        for k,j in [('item',5),('slot',2),('cat',6),('position',8),('type',13),('source',14)]:
            p[prefix+'_'+k] = z[:,j]
    p['right_event_slot'] = b[:,12]; p['left_event_slot'] = b[:,12]+1
    assert (a[:,5]!=b[:,5]).all()

    loaded=dict(np.load(name('real','pairs')))
    keep = ((loaded['left_target']==1) & (loaded['right_target']==1) &
            (loaded['left_event_slot'] == loaded['right_event_slot']+1))
    w = {k:v[keep] for k,v in loaded.items()
          if k.startswith(('left_','right_')) or k in ('uid','strict','split')}
    g = r['starts'][loaded['part'][keep]]+loaded['menu'][keep]
    # Both original positive items came from the same menu s0=s1.
    menu_info(w,r,g,g,r['succ'][g])
    return p,w,dict(roster=len(r['f']),aligned_source_menus=int((ctx[:,6]==1).sum()),
                    adjacent_aligned_transitions=int(((r['succ']>=0)&(ctx[:,6]==1)&(ctx[r['succ'],6]==1)).sum()),
                    positive_latest=len(left),positive_oldest_added=len(right),full_sequences=len(a))


def metadata(d, between):
    n=len(d['uid'])
    for side in ('left','right'):
        d[side+'_idx']=np.full(n,-1,'i4')
    if between:
        d['A_in_second_menu']=np.zeros(n,bool); d['B_in_first_menu']=np.zeros(n,bool)
    for part in range(512):
        off,iid,idx,target,cat=load_shard(part,('offset','iid','idx','target','cat'))
        for side,k,other in [('left',0,'right'),('right',1,'left')]:
            ix=np.flatnonzero(d[f'part{k}']==part); m=d[f'menu{k}'][ix]
            z=off[m]+d[side+'_slot'][ix]
            np.testing.assert_array_equal(iid[z],d[side+'_item'][ix])
            np.testing.assert_array_equal(cat[z],d[side+'_cat'][ix])
            assert (target[z]==1).all()
            d[side+'_idx'][ix]=idx[z]
            if between:
                found = [np.any(iid[off[j]:off[j+1]]==v) for j,v in zip(m,d[other+'_item'][ix])]
                d['B_in_first_menu' if k==0 else 'A_in_second_menu'][ix]=found
    if between:d['exclusive']=~(d['A_in_second_menu']|d['B_in_first_menu'])


def histories(d,r,paths):
    hist=np.load(SOURCE/'history-tokens.npy',mmap_mode='r')
    length=np.load(SOURCE/'history-length.npy',mmap_mode='r')
    where=r['look'][d['g2']]; l=d['left_event_slot']; b=d['right_event_slot']
    assert (where>=0).all() and (l==b+1).all() and (length[where]>l).all()
    for side,slot in [('left',l),('right',b)]:
        x=hist[where,slot]
        for k,shift,mask in [('item',0,0xffffffff),('cat',32,255),('type',40,255),('source',48,255)]:
            np.testing.assert_array_equal((x>>shift)&mask,d[side+'_'+k].astype('u8')&mask)
    j=l[:,None]+np.arange(1,PRIOR+1)
    valid=j<length[where,None]; tok=hist[where[:,None],np.minimum(j,255)]
    d['history_len']=valid.sum(1).astype('i1')
    for k,shift,mask in [('item',0,0xffffffff),('cat',32,255),('type',40,255),('source',48,255)]:
        d['history_'+k]=np.where(valid,(tok>>shift)&mask,0).astype('i4' if k=='item' else 'i1')
    n=len(l); d['history_idx']=np.full((n,PRIOR),-1,'i4')
    d['left_history_idx']=np.full(n,-1,'i4');d['right_history_idx']=np.full(n,-1,'i4')
    allslots=np.column_stack((l,b,j)); allvalid=np.column_stack((np.ones((n,2),bool),valid))
    out=np.full(allslots.shape,-1,'i4')
    for part in range(512):
        rows=np.flatnonzero(d['part2']==part)
        if not len(rows):continue
        menus=d['menu2'][rows]; sl=allslots[rows]; mask=allvalid[rows]; raw_idx=load_shard(part,('hidx',))[0]
        vals=np.array(raw_idx[menus[:,None],np.minimum(sl,127)],copy=True)
        deep=np.flatnonzero(np.any(mask & (sl>=128),axis=1))
        if len(deep):
            tab=pl.read_parquet(paths[part],columns=['history__item_id__embedding_idx']).to_series()
            # Only read raw lists from menus whose needed slot exceeds the staged cap.
            ids=np.unique(menus[deep])
            lists=dict(zip(ids,tab.gather(ids).to_list()))
            for j0 in deep:
                q=mask[j0]&(sl[j0]>=128)
                vals[j0,q]=np.asarray(lists[menus[j0]],dtype='i4')[sl[j0,q]]
        vals[~mask]=-1;out[rows]=vals
    d['left_history_idx'],d['right_history_idx'],d['history_idx']=out[:,0].copy(),out[:,1].copy(),out[:,2:].copy()


def census(d):
    maximum_gap=np.maximum(d['t1']-d['t0'],d['t2']-d['t1']); result={}
    for period,period_mask in [('all',np.ones(len(maximum_gap),bool)),('early',d['split']==1),('unseen_late',d['split']==2)]:
        result[period]={}
        for name,mask in [('all',maximum_gap>=0),('exclusive',d['exclusive']),('strict',d['strict']),('exclusive_strict',d['exclusive']&d['strict']),
                         ('exclusive_both_24h',d['exclusive']&(maximum_gap<=86400)),('exclusive_both_1h',d['exclusive']&(maximum_gap<=3600))]:
            q=period_mask&mask
            result[period][name]=dict(pairs=int(q.sum()),buyers=len(np.unique(d['uid'][q])),
                         category_changed=int((q&(d['left_cat']!=d['right_cat'])).sum()),
                         code_changed=int((q&((d['left_type']!=d['right_type'])|(d['left_source']!=d['right_source']))).sum()),
                         two_known_candidate_indices=int((q&(d['left_idx']>=0)&(d['right_idx']>=0)).sum()))
    return result


def main():
    WORK.mkdir(exist_ok=True)
    r=dict(np.load(SOURCE/'roster.npz'))
    ctx=np.concatenate([np.load(SOURCE/'anchor16'/f'{p:03d}'/'context.npy') for p in range(512)])
    between,within,report=make_pairs(r,ctx); paths=inventory('train')
    for name,d in [('between',between),('within',within)]:
        metadata(d,name=='between');histories(d,r,paths)
        save(WORK/(name+'.npz'),**d)
        if name=='between':
            report['counts']=census(d)
            print(report['counts'],flush=True)
    report['within_pairs']=len(within['uid'])
    write(HERE/'support.json',report)


if __name__=='__main__':main()
