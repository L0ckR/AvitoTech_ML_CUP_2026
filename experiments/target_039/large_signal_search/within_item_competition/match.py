"""Hold the listing fixed and pair actual selections with non-selections under closely matched exposures."""
import json
import numpy as np
import polars as pl
from .dataset import HERE,WORK,hashed,FIELDS,PANEL

CUT=1789430400  # 15 September UTC


def candidates(d,selected,eligible,seed,exact_slot=False):
    ix=np.flatnonzero(selected&eligible);rng=np.random.default_rng(seed)
    f,uid,ts,item,y,pos,n,own,cos,hc,glob=[d[k].to_numpy() for k in ('feed_id','user_id','timestamp','item_id','target','pos','size','utility','buyer_cos','recent_cos','global_mean')]
    # Compare like-length slates and search all observed positions within each band, starting from the closest buyer profiles.
    category=d['category'].to_numpy();band=np.digitize(n,[24,51,120]);key=(item.astype('i8')*4+band);negative=ix[y[ix]==0];order=negative[np.argsort(key[negative],kind='stable')];keys=key[order]
    pp=ix[y[ix]>0];lo=np.searchsorted(keys,key[pp]);hi=np.searchsorted(keys,key[pp],side='right');valid=hi>lo;pp=pp[valid];lo,hi=lo[valid],hi[valid]
    matched=[]
    for a in range(0,len(pp),8192):
        b=pp[a:a+8192];h=hi[a:a+8192];l=lo[a:a+8192];m=h-l
        # Exhaust smaller pools, visit up to 96 uniform alternatives in larger pools.
        j=np.arange(96); idx=np.where(m[:,None]<=96,l[:,None]+(j%m[:,None]),l[:,None]+(rng.random((len(b),96))*m[:,None]).astype('i8'));q=order[idx];v=b[:,None]
        dp=np.abs(pos[v].astype('f4')-pos[q]);dt=np.abs(ts[v].astype('f8')-ts[q])/86400;du=np.abs(own[v]-own[q]);dc=np.abs(cos[v]-cos[q]);dh=np.abs(hc[v]-hc[q]);dm=np.abs(glob[v]-glob[q]);dn=np.abs(np.log(n[v]/n[q]));
        ok=(uid[v]!=uid[q])&(category[v]==category[q])&(dp<=np.where(pos[v]<10,2,5))&(dt<=2.25)&(du<=.8)&(dc<=.19)&(dh<=.24)&(dm<=1.)&(dn<=.55)
        if exact_slot:ok&=dp==0
        dist=dp/3+dt/2+du/.3+dc/.10+dh/.13+dm/.55+dn/.4;dist[~ok]=np.inf;best=dist.argmin(1);r=np.arange(len(b));valid=np.isfinite(dist[r,best]);matched.append(np.c_[b[valid],q[r[valid],best[valid]],dist[r[valid],best[valid]]])
    m=np.vstack(matched);m=m[np.lexsort((m[:,2],item[m[:,0].astype(int)]))];items=item[m[:,0].astype(int)];keep=np.r_[True,items[1:]!=items[:-1]]
    m=m[keep]; assert (item[m[:,0].astype(int)]==item[m[:,1].astype(int)]).all()
    return m[:,:2].astype('i4')


def main():
    assert len(list((WORK/'source').glob('*.parquet')))==512
    cols=['feed_id','user_id','timestamp','item_id','target','pos','size','category',*FIELDS,*PANEL]
    d=pl.read_parquet(str(WORK/'source/*.parquet'),columns=cols).join(pl.read_parquet(WORK/'continuation.parquet'),on='feed_id',how='left',validate='m:1')
    assert d['last_pos'].null_count()==0
    y=d['target'].to_numpy();ts=d['timestamp'].to_numpy();uid=d['user_id'].to_numpy();p=d['pos'].to_numpy();cat=d['category'].to_numpy();item=d['item_id'].to_numpy();s=d['size'].to_numpy();
    late=ts>=CUT;early=(~late)&~np.isin(uid,np.unique(uid[late]));assert not np.intersect1d(uid[early],uid[late]).size
    any_later=d['last_pos'].to_numpy()>p;other=np.where(d['last_cat'].to_numpy()==cat,d['other_pos'].to_numpy(),d['last_pos'].to_numpy())>p
    groups=(hashed(item)>>5)%2;data={};report={'raw_shards':512,'panel_occurrences':len(d),'focal_ids':int(np.unique(item).size),'actual_positive_occurrences':int(y.sum()),'feeds':d['feed_id'].n_unique(),'fit_position_before_cut':int(early.sum()),'late_position':int(late.sum()),'cut':CUT,'groups':{}}
    for arm,mask in [('all',np.ones(len(d),bool)),('later',any_later),('other_category_later',other)]:
        for period,use in [('fit',early),('held',late)]:
            pair=candidates(d,use,mask,87322);left,right=pair.T
            name=arm+'_'+period;data[name]=pair;report['groups'][name]=dict(pairs=len(pair),different_buyers=int((uid[left]!=uid[right]).sum()),mean_slot_distance=float(abs(p[left]-p[right]).mean()),median_time_hours=float(np.median(abs(ts[left]-ts[right]))/3600),mean_user_cos_distance=float(abs(d['buyer_cos'].to_numpy()[left]-d['buyer_cos'].to_numpy()[right]).mean()),mean_recent_cos_distance=float(abs(d['recent_cos'].to_numpy()[left]-d['recent_cos'].to_numpy()[right]).mean()))
    idx=np.unique(np.concatenate([x.ravel() for x in data.values()]));d[idx].write_parquet(WORK/'pair-sources.parquet');data={k:np.searchsorted(idx,v).astype('i4') for k,v in data.items()};np.savez(WORK/'pairs.npz',**data)
    (HERE/'matching.json').write_text(json.dumps(report,indent=2)+'\n');print(report['groups'],flush=True)

if __name__=='__main__':main()
