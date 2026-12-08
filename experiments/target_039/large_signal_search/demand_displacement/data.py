"""Infer displaced topics from transitions between consecutive, exactly aligned buyer histories."""
import json
from pathlib import Path
import numpy as np
from ..positive_observability.data.stage import WORK as SOURCE,load_shard
from ..market_calendar.stage import topics
from ..market_calendar.codebook import WORK as BOOK
from ..positive_observability.browsing_passes.next_choice.data import ARCHIVE
from ..sequential_transducer.data import Shard,parts
from ..input_information.sequence_negatives.assess import hash64


HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-demand-displacement')
SLOT=8
BIN=6*3600


def write(k,d):(HERE/(k+'.json')).write_text(json.dumps(d,indent=2,default=lambda q:q.item(),allow_nan=False)+'\n')


def select_topics(ids,cat,code,limit):
    """Mode by distinct listing IDs, ties resolved in favour of the most recent contributing event."""
    slot=np.arange(SLOT)[None,:];good=(slot<limit[:,None])&(ids>0)&(cat>=0)&(cat<54)
    for i in range(1,SLOT):good[:,i]&=~(ids[:,i,None]==ids[:,:i]).any(1)
    selected=[]
    for item in (cat,code):
        eligible=good&(item>=0);count=[]
        for i in range(SLOT):
            count.append(np.sum((item==item[:,i,None])&eligible,axis=1)*eligible[:,i])
        count=np.column_stack(count);arg=count.argmax(1);rows=np.arange(len(arg))
        selected.append((np.where(count[rows,arg]>=2,item[rows,arg],-1).astype('i2'),np.where(eligible,item,-1).astype('i2')))
    return selected


def build_bank():
    r=dict(np.load(SOURCE/'roster.npz'))
    ctx=np.concatenate([np.load(SOURCE/'anchor16'/f'{p:03d}'/'context.npy') for p in range(512)])
    aligned=(ctx[:,6]==1)&(ctx[:,4]>=2)&(ctx[:,3]>0)&(ctx[:,3]<=86400)
    ix=np.flatnonzero(aligned);g=r['succ'][ix];assert (g>=0).all()
    used=np.union1d(ix,g);ids=np.full((len(used),SLOT),-1,'i4');cat=np.full_like(ids,-1)
    sem=cat.copy();code=np.load(BOOK/'train-sid.npy',mmap_mode='r')
    for part in range(512):
        l,h=np.searchsorted(used,r['starts'][part:part+2]);doc=used[l:h]-r['starts'][part]
        if not len(doc):continue
        hid,hidx,hcat=load_shard(part,('hid','hidx','hcat'))
        ids[l:h]=hid[doc,:SLOT];cat[l:h]=hcat[doc,:SLOT];sem[l:h]=topics(hidx[doc,:SLOT],cat[l:h],code)
    o,p=np.searchsorted(used,ix),np.searchsorted(used,g)
    old=select_topics(ids[o],cat[o],sem[o],np.full(len(ix),SLOT))
    new=select_topics(ids[p],cat[p],sem[p],np.minimum(ctx[ix,4],SLOT))
    output={}
    for level,(a,aa),(b,bb) in zip(('category','within_category'),old,new):
        # Origin has vanished, destination was absent and each has multiple distinct observations.
        ok=(a>=0)&(b>=0)&(a!=b)&~(aa==b[:,None]).any(1)&~(bb==a[:,None]).any(1)
        if level=='within_category':ok&=(a//64==b//64)
        ids0=np.flatnonzero(ok);ordered=ids0[np.lexsort((r['f'][ix[ids0]],r['time'][g[ids0]],r['uid'][ix[ids0]]))]
        best=ordered[np.r_[True,np.diff(r['uid'][ix[ordered]])!=0]]
        out={k:v[best].copy() for k,v in dict(a=a,b=b,uid=r['uid'][ix],t=r['time'][g],gap=ctx[ix,3],
          old_feed=r['f'][ix],new_feed=r['f'][g],old_global=ix,new_global=g,added=ctx[ix,4],strict_overlap=ctx[ix,5]).items()}
        bits=hash64(out['uid'].astype('u8')+np.uint64(731193));out['panel']=(bits%2).astype('i1')
        np.savez(WORK/(level+'.npz'),**out)
        output[level]={'eligible_snapshot_pairs':int(ok.sum()),'distinct_buyers':len(best),'earliest_observed':int(out['t'].min()),'latest_observed':int(out['t'].max())}
    return dict(train_menus=len(ctx),trusted_snapshot_pairs_2new_24h=len(ix),bank=output)


def official():
    d=np.load(ARCHIVE);off=d['off'];key=d['f'][off[:-1]];ids=d['i'];code=np.load(BOOK/'val-sid.npy',mmap_mode='r')
    old=np.full((len(key),2),-1,'i2');dest=np.full((len(ids),2),-1,'i2');seen=np.zeros(len(key),bool)
    for part in parts('val'):
        sh=Shard('val',part);j=np.searchsorted(key,sh.feed);np.testing.assert_array_equal(key[j],sh.feed);seen[j]=True
        anchors=select_topics(sh.hid[:,:SLOT],sh.hcat[:,:SLOT],topics(sh.hidx[:,:SLOT],sh.hcat[:,:SLOT],code),np.minimum(sh.hlen,SLOT))
        old[j]=np.column_stack([q[0] for q in anchors])
        s=topics(sh.idx,sh.cat,code)
        for g,h in enumerate(j):
            a,b=sh.offset[g:g+2];srt=np.argsort(sh.iid[a:b],kind='stable')+a
            np.testing.assert_array_equal(ids[off[h]:off[h+1]],sh.iid[srt]);dest[off[h]:off[h+1]]=np.column_stack((sh.cat[srt],s[srt]))
    assert seen.all()
    np.savez(WORK/'official.npz',a=old,b=dest)
    return {'menus':len(key),'rows':len(dest),'min_official_time':int(d['t'].min()),'max_official_time':int(d['t'].max())}


def main():
    WORK.mkdir(exist_ok=True)
    r=build_bank();r['official']=official();write('support',r);print(r,flush=True)
if __name__=='__main__':main()
