"""Nearest whole buyers, joint match of the chosen and passed offers to the real slate."""
import json
import sys
import time
from pathlib import Path
import numpy as np
import polars as pl
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
sys.path.append('/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages')
import torch
from experiments.target_039.large_signal_search.conditional_audience.data import WORK as TRAIN, CUT
from experiments.target_039.large_signal_search.market.graph import embeddings, RAW_TRAIN, RAW_VAL
from experiments.target_039.large_signal_search.exact_covisits.release.features import VAL
from experiments.target_039.large_signal_search.choice_expert.evaluate import FIT_END,TUNE_END
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-neighbor-choice-slates')
WORK.mkdir(exist_ok=True)
def norm(x):
    x=x.astype('f4');return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-7)
def cuda(x): return torch.from_numpy(np.ascontiguousarray(x)).to('cuda')
def source():
    p=pl.read_parquet(TRAIN/'pairs.parquet')
    al=np.load(TRAIN/'crossed/offers.npy',mmap_mode='r')
    keys=['item_id','ix','category_id']
    iid,ix,c=[p[k].to_numpy() for k in keys]
    df=[]
    for s,tag in enumerate(['positive','negative']):
        d,ts=p[tag].to_numpy(),p[tag+'_t'].to_numpy()
        alt=al[:,s];ok=(alt[:,0]>0)&(alt[:,2]==c)&(alt[:,1]>=0)
        # Canonical pair orientation does not identify the chosen arm.
        order=iid<alt[:,0]
        # 'left' is always the lower ID, 'sign' says whether that option won.
        a,b=np.where(order,ix,alt[:,1]),np.where(order,alt[:,1],ix)
        ida,idb=np.minimum(iid,alt[:,0]),np.maximum(iid,alt[:,0])
        pa,pb=np.where(order,alt[:,4],alt[:,3]),np.where(order,alt[:,3],alt[:,4])
        df.append(pl.DataFrame(dict(doc=d[ok],time=ts[ok],cat=c[ok],ia=a[ok],ib=b[ok],aa=ida[ok],ab=idb[ok],pa=pa[ok],pb=pb[ok],sign=np.where(order==(s==0),1,-1)[ok].astype('i1'))))
    d=pl.concat(df).with_columns(pl.struct('aa','ab').hash(seed=18312).alias('random')).sort('doc','cat','random').unique(['doc','cat'],keep='first',maintain_order=True).drop('random')
    assert d.select('doc','cat').is_duplicated().sum()==0 and (d['aa']<d['ab']).all() and (d['pa']-d['pb']).abs().max()<=10
    return d
def bank(d,users,table):
    out={}
    ts=d['time'].to_numpy();cc=d['cat'].to_numpy();s=d['sign'].to_numpy()
    strata=np.column_stack([cc,ts//172800,d['pa'].to_numpy()//3,d['pb'].to_numpy()//3])
    _,cell=np.unique(strata,axis=0,return_inverse=True)
    rng=np.random.default_rng(791453)
    sham=np.empty_like(s)
    orig=np.argsort(cell,kind='stable');src=np.lexsort((rng.random(len(cell)),cell));sham[orig]=s[src]
    np.testing.assert_array_equal(np.bincount(cell,weights=sham),np.bincount(cell,weights=s))
    for c0 in np.unique(cc):
        m=np.flatnonzero(cc==c0)
        # Profile zero has no nearest-user interpretation.
        docs=d['doc'].to_numpy()[m];uu=users[docs]
        keep=np.any(uu!=0,axis=1);m=m[keep];uu=uu[keep]
        if len(m)<4:continue
        out[int(c0)]=(cuda(norm(uu)).half(),cuda(norm(table[d['ia'].to_numpy()[m]])).half(),
            cuda(norm(table[d['ib'].to_numpy()[m]])).half(),cuda(np.column_stack((s[m],sham[m])).astype('f4')))
    return out
def source_query(d,users,table):
    docs=d['doc'].to_numpy();cats=d['cat'].to_numpy();n=len(d)
    ids=np.arange(2*n,dtype='i4').reshape(-1,2)
    v=np.stack([table[d['ia'].to_numpy()],table[d['ib'].to_numpy()]],axis=1).reshape(-1,128)
    q=dict(user=np.asarray(users[docs]),uid=docs,cat=cats,t=d['time'].to_numpy(),vec=v,arr=[r for r in ids],
           lens=np.full(n,2),qf=np.arange(n),sign=d['sign'].to_numpy(),items=np.column_stack((d['aa'].to_numpy(),d['ab'].to_numpy())))
    return q
def official_query():
    cols=['item_id','category_id','item_id__embedding_idx']
    raw=pl.read_parquet(str(VAL/'*.parquet'),columns=['feed_id','user_id','timestamp','user_embedding',*cols]).sort('feed_id').with_row_index('qid')
    rs=raw.select('feed_id','qid',*cols).explode(*cols).sort('feed_id','item_id').with_row_index('r')
    ix=rs[cols[2]].to_numpy();v=np.asarray(embeddings(RAW_VAL)[ix.clip(0)]);v[ix<0]=0
    gr=(rs.filter((pl.col(cols[2])>=0)&(pl.col('category_id')>=0)).group_by('qid','category_id').agg(pl.col('r')).filter(pl.col('r').list.len()>=2).sort('qid','category_id'))
    ids=gr['qid'].to_numpy();rows=gr['r']
    uu=raw['user_embedding'].explode().to_numpy().reshape(-1,128)
    q=dict(user=uu,uid=raw['user_id'].to_numpy(),t=raw['timestamp'].to_numpy(),cat=gr['category_id'].to_numpy(),qf=ids,
           arr=rows.to_list(),lens=gr['r'].list.len().to_numpy(),vec=v)
    return q,rs.select('feed_id','item_id')
def wrong_buyers(q):
    ff=q['qf'];uid=q['uid'][ff].copy()
    # Anonymous profiles can be genuine; anonymous feeds may stand in for one another.
    uid=np.where(uid>0,uid.astype('i8'),-ff.astype('i8')-1)
    uu=norm(q['user'])
    t=q['t'][ff];bucket=np.ceil(np.log2(q['lens'])).astype('i4')
    period=np.where(t<=FIT_END,0,np.where(t<=TUNE_END,1,2))
    vec=q['vec'];prior=np.zeros(len(ff))
    for j,idx in enumerate(q['arr']):
        prior[j]=np.dot(norm(vec[idx]).mean(0),uu[ff[j]])
    keys=np.column_stack((q['cat'],bucket,period));_,group=np.unique(keys,axis=0,return_inverse=True)
    o=np.lexsort((ff,prior,group));groups=group[o];bounds=np.r_[0,np.flatnonzero(np.diff(groups))+1,len(o)]
    donors=np.full(len(ff),-1,'i4')
    for l,r in zip(bounds[:-1],bounds[1:]):
        seq=o[l:r]
        if len(seq)<2:continue
        for shift in [1,-1,2,-2,3,-3,7,-7]:
            perm=np.roll(seq,shift);ok=(uid[perm]!=uid[seq])&(donors[seq]<0)
            donors[seq[ok]]=ff[perm[ok]]
    return donors
@torch.inference_mode()
def apply(q,banks):
    ff=q['qf'];n=len(q['vec']);op=np.zeros((n,7),'f4')
    user=norm(q['user']);don=wrong_buyers(q)
    ok=(don>=0)&np.any(user[ff]!=0,axis=1)&np.any(user[don.clip(0)]!=0,axis=1)
    pool=q['cat'];lens=q['lens'];sizebin=np.ceil(np.log2(lens)).astype('i4')
    for cc,(profiles,a,b,sign) in banks.items():
        in_cat=ok&(pool==cc)
        for nb in np.unique(sizebin[in_cat]):
            indices=np.flatnonzero(in_cat&(sizebin==nb));kcap=min(96,len(profiles))
            # Keep resident candidate-by-witness tensors within ~60 MB.
            bs=min(256,max(12,int(3_000_000/(kcap*(2**nb)))))
            for at in range(0,len(indices),bs):
                g=indices[at:at+bs];width=int(lens[g].max())
                slot=np.zeros((len(g),width),'i4')
                for z,j in enumerate(g):slot[z,:lens[j]]=q['arr'][j]
                valid=cuda(np.arange(width)[None,:]<lens[g,None])
                vv=cuda(norm(q['vec'][slot])).half()
                outputs=[]
                for which in (ff[g],don[g]):
                    sim,loc=(cuda(user[which]).half()@profiles.T).topk(kcap,dim=1)
                    ca=(a[loc]@vv.transpose(1,2)).float().masked_fill(~valid[:,None,:],-2)
                    cb=(b[loc]@vv.transpose(1,2)).float().masked_fill(~valid[:,None,:],-2)
                    def excluding(x):
                        sv,si=x.topk(2,dim=2)
                        return sv[:,:,0,None].expand_as(x).clone().scatter_(2,si[:,:,:1],sv[:,:,1:2])
                    ab=torch.minimum(ca,excluding(cb));ba=torch.minimum(cb,excluding(ca))
                    pa=((ab-.70)/.30).clamp_min(0).square();pb=((ba-.70)/.30).clamp_min(0).square()
                    w=(6*(sim.float()-sim[:,0:1])).exp()[:,:,None]
                    mass=(w*(pa+pb)).sum(1);delta=(pa-pb)*w/(.25+mass[:,None,:])
                    sc=delta.transpose(1,2)@sign[loc]
                    valid_vote=((torch.maximum(ab,ba)>=.7)&((ab-ba).abs()>.02))
                    strict=((torch.maximum(ab,ba)>=.9)&((ab-ba).abs()>.02))
                    outputs.append((sc,valid_vote.sum(1),strict.sum(1),mass))
                pred=torch.stack([outputs[0][0][:,:,0],outputs[0][0][:,:,1],outputs[1][0][:,:,0],outputs[0][1],outputs[0][2],outputs[1][1],outputs[0][3]],dim=-1)
                valid_np=valid.cpu().numpy()
                op[slot[valid_np]]=pred.cpu().numpy()[valid_np]
        if cc%10==0:print('scored category',cc,flush=True)
    assert np.isfinite(op).all()
    return op
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert torch.cuda.is_available()
    start=time.monotonic()
    d=source();u=np.load(TRAIN/'buyers.npy',mmap_mode='r');tab=embeddings(RAW_TRAIN)
    old=d.filter(pl.col('time')<CUT);hold=d.filter(pl.col('time')>=CUT)
    assert not np.intersect1d(old['doc'].to_numpy(),hold['doc'].to_numpy()).size
    print('bank',len(d),len(old),len(hold),'age',int(d['time'].max()),flush=True)
    bh=bank(old,u,tab);qh=source_query(hold,u,tab);v=apply(qh,bh)
    np.savez(WORK/'hist.npz',scores=v.reshape(len(hold),2,-1),sign=qh['sign'],category=qh['cat'],doc=hold['doc'].to_numpy())
    del bh,v,qh
    torch.cuda.empty_cache()
    q,keys=official_query()
    assert int(d['time'].max())<int(q['t'].min())
    print('official starting',len(keys),len(q['qf']),time.monotonic()-start,flush=True)
    v=apply(q,bank(d,u,tab))
    keys.with_columns([pl.Series(k,v[:,i]) for i,k in enumerate(['real','sham','wrong','coverage','strict','wrong_coverage','mass'])]).write_parquet(WORK/'val.parquet')
    snap=dict(archive_contests=len(d),early=len(old),held=len(hold),distinct_donors=d['doc'].n_unique(),latest_archive=int(d['time'].max()),
              earliest_official=int(q['t'].min()),query_groups=len(q['qf']),candidate_rows=len(v),seconds=time.monotonic()-start)
    (HERE/'source.json').write_text(json.dumps(snap,indent=2)+'\n');print(snap,flush=True)
if __name__=='__main__':main()
