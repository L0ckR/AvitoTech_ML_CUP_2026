"""Training source and balanced geometry for the third nonedge action pilot."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from .. import data as native
from ..diagnostics.position import feed_depths, fetch

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-crossed-slate-r02-reached')
TAGS = tuple(f'early-{arm}-{group}' for arm in ['reached','matched'] for group in ['same','diff'])
NAMES = [f'{geometry}_{buyer}' for geometry in ['first','last','gap','length'] for buyer in [1,2]]


def match(tag, last, end, blocked):
    original = native.TRAJECTORY / ('early-' + tag)
    roster = native.arr(original,'roster')
    pos, third, _ = fetch('early-'+tag,last,end,None)
    clean = (pos.max(2) < third).all(1)
    cats = native.arr(original,'cat').reshape(-1,4)
    stable_category=(cats[:,0]==cats[:,3]) & (cats[:,1]==cats[:,2])
    length = native.arr(original,'size').reshape(-1,4)[:,::2]
    first, final = pos.min(2), pos.max(2)
    gap = final-first
    geometry = np.column_stack([first,final,gap,length])
    # Raw depth 1 vs 2 is similar. The additive offsets set the absolute calipers at shallow depths.
    transformed = np.log(geometry + np.repeat([8,8,6,30],2))
    orient = pos[:,0,0]<pos[:,0,1]
    assert np.all(orient != (pos[:,1,0]<pos[:,1,1]))
    block = np.column_stack([cats[:,:2],orient,np.searchsorted([50,119],length),
                             (first>20), (gap>20)]).astype('i2')
    _,ix = np.unique(block,axis=0,return_inverse=True)
    okay = stable_category & ~np.isin(roster[:,4:6],np.array(sorted(blocked),'i8')).any(1)
    order = np.argsort(ix,kind='stable')
    edges = []
    for rows in np.split(order,np.flatnonzero(np.diff(ix[order]))+1):
        rows = rows[okay[rows]]
        q, c = rows[clean[rows]], rows[~clean[rows]]
        if not len(q) or not len(c): continue
        top = min(12,len(c))
        _,neighbours = cKDTree(transformed[c]).query(transformed[q],k=np.arange(1,top+1))
        ct = c[neighbours.ravel()]; qt = np.repeat(q,top)
        delt = abs(transformed[qt]-transformed[ct])
        valid = (delt[:,:6].max(1)<=np.log(1.85)) & (delt[:,6:].max(1)<=np.log(1.65))
        edges.extend(zip(np.linalg.norm(delt[valid],axis=1),qt[valid],ct[valid]))
    edges.sort()
    chosen=[]; used=set()
    for d,q,c in edges:
        if q in used or c in used: continue
        chosen.append((q,c)); used.update((q,c))
        if len(chosen)==4096: break
    chosen=np.array(chosen,dtype='i4').reshape(-1,2)
    # Use complete optimizer minibatches. Adjacent rows here are nearest geometric matches.
    chosen=chosen[:len(chosen)//32*32]
    assert len(chosen)>0 and np.array_equal(block[chosen[:,0]],block[chosen[:,1]])
    a,b=geometry[chosen[:,0]],geometry[chosen[:,1]]
    pooled=np.sqrt((a.var(0)+b.var(0))/2)
    summary=dict(source=len(roster),unstable_item_categories_excluded=int((~stable_category).sum()),source_clean=int(clean.sum()),chosen_per_arm=len(chosen),
                 exact_blocks=int(len(np.unique(ix[chosen[:,0]]))),clean_share_retained=float(len(chosen)/clean.sum()),
                 feature_columns=NAMES,mean_clean=a.mean(0).tolist(),mean_matched=b.mean(0).tolist(),
                 std_difference=((a.mean(0)-b.mean(0))/np.maximum(pooled,1.e-8)).tolist(),
                 absolute_difference_median=np.median(abs(a-b),axis=0).tolist(),
                 absolute_difference_p90=np.quantile(abs(a-b),.9,axis=0).tolist(),
                 exact_blocks_fields=['cat_A','cat_B','A_earlier_both','length1[50,119]','length2[50,119]',
                                     'first1>20','first2>20','gap1>20','gap2>20'])
    return chosen,np.asarray(roster),pos.astype('i2'),summary


def prepare():
    WORK.mkdir(exist_ok=True)
    last,end=feed_depths()
    ro={}; ix={}; po={}; coverage={}; blocked=set()
    for group in ['diff','same']:
        pairs,r,p,coverage[group]=match(group,last,end,blocked)
        for col,arm in enumerate(['reached','matched']):
            t=f'early-{arm}-{group}'; inds=pairs[:,col]
            ro[t]=r[inds]; ix[t]=inds; po[t]=p[inds]
        buyers=r[pairs,4:6].ravel(); assert len(np.unique(buyers))==len(buyers)
        assert not blocked.intersection(buyers.tolist()); blocked.update(buyers.tolist())
    native.save_json(HERE/'matching.json',coverage)
    feeds=np.unique(np.vstack(list(ro.values()))[:,2:4]); assert len(feeds)==len(blocked)
    for key in ro:np.savez(WORK/(key+'-roster.npz'),roster=ro[key],index=ix[key],position=po[key])
    print('MATCHED',[(k,x['chosen_per_arm'],np.max(np.abs(x['std_difference']))) for k,x in coverage.items()],flush=True)
    paths=native.inventory('train');bank=native.embeddings(native.RAW_TRAIN)
    jobs=[(j,parts,fold,feeds,paths,WORK,bank) for j,(parts,fold) in enumerate(native.groups())]
    with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(native.build_block,jobs))
    with patch.object(native,'TAGS',TAGS):report=native.pack(WORK,ro,ix,po)
    vals={k:native.arr(WORK,k) for k in ['pos','iid','label','off']};off=vals['off']
    for t in TAGS:
        archive=np.load(WORK/(t+'.npz')); checks=[]
        for r,g,p in zip(archive['roster'],archive['gids'],archive['positions']):
            witnessed=[]
            for buyer,j in enumerate(g):
                span=slice(off[j],off[j+1]); pos=vals['pos'][span]; items=vals['iid'][span]; end=int(pos.max())
                valid=(pos>p[buyer].max())&(pos<end)&((end>=30)|(pos!=end-2))&(items!=r[0])&(items!=r[1])
                witnessed.append(bool(np.any(valid & (vals['label'][span]>0))))
            checks.append(all(witnessed))
        assert all(checks) if 'reached' in t else not any(checks)
    report.update(check_third_item_id_distinct_every_selected_source_feed=True,source_uid_globally_unique_count=len(blocked))
    native.save_json(WORK/'ready.json',report)
    print('STAGED',len(feeds),flush=True)


class Source(native.Source):
    def __init__(self,normalization):
        self.mean=np.asarray(normalization['mean'],'f4');self.scale=np.asarray(normalization['scale'],'f4')
        assert normalization['features']==native.FEATURES
        self.bank=native.embeddings(native.RAW_TRAIN)
        for k in (*native.FIELDS,'off','hoff'):setattr(self,k,native.arr(WORK,k))
        self.slots={};self.gids={};self.rosters={};self.sizes={}
        for arm in ['reached','matched']:
            for k,store in [('roster',self.rosters),('gids',self.gids),('slots',self.slots)]:
                store[arm]=np.concatenate([np.load(WORK/f'early-{arm}-{g}.npz')[k] for g in ['same','diff']])
            self.sizes[arm]=self.size[self.gids[arm]]


if __name__=='__main__':prepare()
