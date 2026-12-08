"""Equal intervention budget, fixed without outcomes on older OOF slates."""
import json
import numpy as np
import polars as pl
from scipy.special import ndtri
from scipy.stats import rankdata
from .data import HERE,WORK
from .train import ARMS
from ..choice_expert.evaluate import BINS,FIT_END,TUNE_END,components,ranked_metrics,official_scorer,transfer


def increments(value,gate,rank,d,mask):
    # Only the candidate's relative score against other consensus-tail listings in the same slate and band is actionable.
    # Rank ties retain equal scores. Small cells supply no tail comparison.
    ix=np.flatnonzero(gate&mask)
    band=(rank[ix]-31)//16
    order=np.lexsort((d['item'][ix],band,d['feed'][ix]))
    rows=ix[order];groups=(d['feed'][rows].astype('i8')<<16)|band[order]
    cut=np.r_[0,np.flatnonzero(np.diff(groups))+1,len(rows)]
    z=np.zeros(len(gate),'f4');sh=np.zeros_like(z)
    rng=np.random.default_rng(149526)
    for l,h in zip(cut[:-1],cut[1:]):
        if h-l<4:continue
        v=rows[l:h]
        if np.all(value[v]==value[v[0]]):continue
        pct=(rankdata(value[v],method='average')-.5)/len(v)
        weight=np.maximum(0.,ndtri(pct))
        z[v]=weight
        shift=rng.integers(1,len(v));sh[v]=np.roll(weight,shift)
    return z,sh


def crossing_budget(z,anchor,gate,rank,ctx):
    m=ctx['cal']
    feeds=ctx['feed'][m];st,sz=components(feeds)
    covered=np.add.reduceat(gate[m].astype(int),st)>0
    top_10=np.maximum.reduceat(np.where(rank[m]==10,anchor[m],-np.inf),st)
    need=np.full(len(feeds),np.inf)
    use=z[m]>0
    need[use]=(np.repeat(top_10,sz)[use]-anchor[m][use])/z[m][use]
    first=np.minimum.reduceat(need,st)[covered]
    mult=np.quantile(first,.25,method='higher')+1e-5
    assert mult>0 and np.isfinite(mult)
    return float(mult),float(np.mean(first<=mult)),int(covered.sum())


def main():
    with np.load(WORK/'context.npz') as pack:d={k:pack[k] for k in pack.files}
    with np.load(WORK/'outputs.npz') as pack:pred={k:pack[k] for k in pack.files}
    c=pl.read_parquet(WORK/'consensus.parquet',columns=['support','release_rank'])
    gate=c['support'].to_numpy();rank=c['release_rank'].to_numpy()
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    f,item,y,t,anchor=(d[k] for k in ('feed','item','target','ts','anchor'))
    params={};scores={'release':anchor}
    for k in ARMS:
        p,pnull=increments(pred['nested_'+k],gate,rank,d,d['cal'])
        z,sh=increments(pred[k],gate,rank,d,t>FIT_END)
        coef,portion,n=crossing_budget(p,anchor,gate,rank,d)
        params[k]={'coefficient':coef,'calibration_fraction':portion,'eligible_cal_feeds':n}
        scores[k]=(anchor+coef*z).astype('f4')
        if k=='specialist':
            nc,nprop,_=crossing_budget(pnull,anchor,gate,rank,d)
            params['within_band_rotation']={'coefficient':nc,'calibration_fraction':nprop,'eligible_cal_feeds':n}
            scores['within_band_rotation']=(anchor+nc*sh).astype('f4')
    wav={}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy,gg=f[mask],item[mask],y[mask],gate[mask];st,sz=components(ff)
        decl={};hit={};nd={};entries={};tops={}
        for k,s in scores.items():
            sc=s[mask]
            nd[k],top=ranked_metrics(sc,ff,ii,yy);tops[k]=yy[top]>0
            np.testing.assert_allclose(nd[k].mean(),judge(pl.DataFrame({'feed_id':ff,'score':sc,'target':yy}))['ndcg'],rtol=0,atol=1e-12)
            order=np.lexsort((ii,yy,-sc,ff))
            rp=np.empty(len(ff),'i4');rp[order]=np.arange(len(ff))-np.repeat(st,sz)+1
            hit[k]=rp<=10;entries[k]=int(np.sum(np.maximum.reduceat((gg&hit[k]).astype(int),st)>0))
        def compare(name,ref):
            dif=nd[name]-nd[ref];up=hit[name]&~hit[ref];down=hit[ref]&~hit[name]
            return {'delta_ndcg':float(dif.mean()),'delta_public':transfer(dif,sz,bins),'entries_top10':int(up.sum()),
                    'positive_entries':int(yy[up].sum()),'positive_displaced':int(yy[down].sum()),
                    'helped':int((dif>1e-12).sum()),'harmed':int((dif< -1e-12).sum()),
                    'firsts_fixed':int((tops[name]&~tops[ref]).sum()),'firsts_lost':int((~tops[name]&tops[ref]).sum())}
        decl={k:compare(k,'release') for k in scores if k!='release'}
        wav[wave]={'feeds':len(st),'feeds_with_a_promoted_dark_top10':entries,'versus_release':decl,'specialist_vs_ordinary':compare('specialist','ordinary'),
                   'specialist_vs_rotation':compare('specialist','within_band_rotation')}
    out={'design':'Post-primary stress diagnostic. All true labels excluded when choosing intervention size; fixed aim: a promoted 31+ item in top 10 for 25% of eligible OOF feeds. Separate per-arm magnitude, no selection on later waves. The use of later-wave features for ranking is per-slate only.',
         'calibration':params,'waves':wav}
    (HERE/'stress.json').write_text(json.dumps(out,indent=2)+'\n')
    print(params,{k:v['versus_release']['specialist'] for k,v in wav.items()},flush=True)


if __name__=='__main__':main()
