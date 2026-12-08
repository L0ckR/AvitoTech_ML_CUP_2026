"""Real within-slate choices and complete evaluation lists for returning known users."""
import argparse,json
import numpy as np
import polars as pl
from .data import WORK,HERE,CUT,STAGE,normalize,RAW_TRAIN,RAW_VAL
from .donor import tangent,transport,dot
from ..market.graph import embeddings

ANON=[f'f{k}' for k in range(1,6)]
FEATURES=['current','old','histmax','histmean','back','foreign','population','personal_center','ordered_resid','rho','age','two_prior']

def features(a,g,dd,at,indices,hlist,tab,model,center):
    current=normalize(g['vec'][at]);p=g['prev'][at];old=normalize(a['vec'][p]);p2=g['earlier'][at];older=normalize(a['vec'][p2.clip(0)]);foreign=dd[at];dc=normalize(a['vec'][foreign]);do=normalize(a['vec'][a['prev'][foreign]]);back=normalize(tangent(old,current));sh=normalize(transport(tangent(do,dc),dc,current));pop=normalize(tangent(np.column_stack([current,np.ones(len(at),'f4')])@model,current));personal=normalize(tangent((old+older)*.5,current));personal[p2<0]=back[p2<0];ir=normalize(back-dot(back,personal)[:,None]*personal);ir[p2<0]=0
    v=normalize(tab[indices.clip(0)].astype('f4'));v[indices<0]=0;h=normalize(tab[hlist.clip(0)].astype('f4'));cs=v@h.transpose(0,2,1);hvalid=hlist>=0;hmax=np.where(hvalid[:,None,:],cs,-1).max(-1);hmax[~hvalid.any(1)]=0;hmean=(cs*hvalid[:,None,:]).sum(-1)/hvalid.sum(1).clip(1)[:,None];s=lambda base:np.einsum('bci,bi->bc',v,base)
    rho=dot(current,old);age=(g['time'][at]-a['time'][p])/86400;shape=hmax.shape
    data=[s(current),s(old),hmax,hmean,s(back),s(sh),s(pop),s(personal),s(ir),np.broadcast_to(rho[:,None],shape),np.broadcast_to(age[:,None],shape),np.broadcast_to((p2>=0)[:,None],shape)]
    # Validate the exact geometric identity independently for all chosen item vectors.
    derived=(data[1]-rho[:,None]*data[0])/np.sqrt((1-rho*rho).clip(1e-9))[:,None];assert float(np.abs(derived-data[4]).max())<.015
    return np.stack(data,axis=-1).astype('f4')

def main(val=False):
    with np.load(WORK/'train.npz') as f:a=dict(f)
    split='val' if val else 'train';g=dict(np.load(WORK/'val.npz')) if val else a;donor=np.load(WORK/f'{split}-donor.npy');move=donor>=0;rng=np.random.default_rng(692271)
    if not val:
        rows=rng.permutation(np.flatnonzero(move&(g['fit']|g['held'])));_,k=np.unique(g['uid'][rows],return_index=True);mask=np.zeros(len(g['uid']),bool);mask[rows[k]]=True;move=mask
    wanted=np.flatnonzero(move);order=wanted[np.argsort(g['feed'][wanted])];sorted_ids=g['feed'][order];root=RAW_VAL if val else RAW_TRAIN;tab=embeddings(root);paths=sorted((RAW_VAL/'impressions').glob('*.parquet')) if val else sorted(json.loads((STAGE/'inventory.json').read_text()).values());params=dict(np.load(WORK/'population.npz'));rawcols=['feed_id','item_id','category_id','item_id__embedding_idx','target','history__item_id__embedding_idx',*ANON]+([] if val else ['pos']);out=[];count=0
    for shard,path in enumerate(paths):
        present=pl.read_parquet(path,columns=['feed_id'])['feed_id'].to_numpy();jj=np.searchsorted(sorted_ids,present).clip(max=len(order)-1);sel=np.flatnonzero(sorted_ids[jj]==present)
        if not len(sel):continue
        df=pl.scan_parquet(path).select(rawcols).filter(pl.col('feed_id').is_in(pl.Series(present[sel]).implode())).collect();record=[]
        for row in df.iter_rows(named=True):
            feed=row['feed_id'];loc=order[np.searchsorted(sorted_ids,feed)];iv=np.asarray(row['item_id__embedding_idx'],'i4');item=np.asarray(row['item_id'],'i4');cat=np.asarray(row['category_id'],'i2');truth=np.asarray(row['target'],'i1');pos=np.zeros(len(item),'i2') if val else np.asarray(row['pos'],'i2');ff=np.nan_to_num(np.asarray([row[z] for z in ANON],'f4').T,nan=0.)
            if val:j=np.arange(len(item))
            else:
                plus=np.flatnonzero((truth>0)&(iv>=0)&(item>0)&(cat>0));j=None
                for z in rng.permutation(plus):
                    neg=np.flatnonzero((truth==0)&(cat==cat[z])&(iv>=0)&(item>0)&~np.isin(item,item[truth>0]));
                    if not len(neg):continue
                    near=neg[np.argsort(np.abs(pos[neg]-pos[z])+rng.random(len(neg))*.001)[:2]];left=np.setdiff1d(neg,near);extra=rng.choice(left,min(4,len(left)),replace=False);j=np.r_[z,near,extra].astype('i4');break
                if j is None:continue
            hh=np.full(12,-1,'i4');h=row['history__item_id__embedding_idx'][:12];hh[:len(h)]=h;record.append((loc,iv[j],hh,item[j],truth[j],ff[j],pos[j]))
        # Fixed-size blocks; for official slates bucket by actual length so padding is modest.
        if val:record.sort(key=lambda r:len(r[1]));
        for k in range(0,len(record),48 if val else 384):
            block=record[k:k+(48 if val else 384)];at=np.array([z[0] for z in block]);sz=np.array([len(z[1]) for z in block]);m=sz.max();iv=np.full((len(at),m),-1,'i4');h=np.stack([z[2] for z in block]);mask=np.arange(m)<sz[:,None]
            for rr,z in enumerate(block):iv[rr,:sz[rr]]=z[1]
            src=features(a,g,donor,at,iv,h,tab,params['M'],params['center'])[mask]; ff=np.concatenate([z[5] for z in block]);data={k:np.repeat(g[c][at],sz) for k,c in [('feed_id','feed'),('user_id','uid'),('timestamp','time')]};data.update(item_id=np.concatenate([z[3] for z in block]),target=np.concatenate([z[4] for z in block]),pos=np.concatenate([z[6] for z in block]));data.update({z:src[:,j] for j,z in enumerate(FEATURES)});data.update({z:ff[:,j] for j,z in enumerate(ANON)});out.append(pl.DataFrame(data));count+=len(at)
        if (shard+1)%128==0:print(split,shard+1,count,flush=True)
    result=pl.concat(out).sort('feed_id','item_id');result.write_parquet(WORK/f'{split}-choices.parquet');print(split,result.shape,count,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--val',action='store_true');main(parser.parse_args().val)
