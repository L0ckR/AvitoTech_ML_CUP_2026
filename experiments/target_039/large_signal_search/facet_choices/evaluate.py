"""Frozen replay and per-positive decomposition for late randomized slates."""
import json
import numpy as np
import polars as pl
from .fit import HERE,WORK,CHOICE,RAW_VAL,embeddings,encode,get_history,profile,WIDTH
from ..choice_expert.evaluate import components,calibration,ranked_metrics,official_scorer,FIT_END,TUNE_END
from ..organic_choices.evaluate import baselines


def export():
    with np.load(CHOICE/'val.npz') as z:
        d={k:z[k] for k in ['uid','feed','item','target','cat','cand_idx','offset','hist_idx','hcat']}
    tbl=embeddings(RAW_VAL)
    mod=dict(np.load(WORK/'dict.npz')); slopes=dict(np.load(WORK/'model.npz')); foreign=dict(np.load(WORK/'donor.npz'))
    donors={k:np.flatnonzero(foreign['groups']==k) for k in np.unique(foreign['groups'])}
    rng=np.random.default_rng(861075)
    n=len(d['item']);out={name:np.zeros(n,'f4') for name in slopes}
    # Group contiguous feeds for batched encoder calls. Profiles depend only on buyer and target category.
    for j in range(0,len(d['feed']),64):
        stop=min(len(d['feed']),j+64);lo,hi=d['offset'][[j,stop]];rows=slice(j,stop);sl=slice(lo,hi);cats=d['cat'][sl];h=d['hist_idx'][rows,:WIDTH];hc=d['hcat'][rows,:WIDTH];_,hf=get_history(h,hc,tbl,mod)
        _,xs=encode(d['cand_idx'][sl],cats,tbl,mod); owner=np.repeat(np.arange(stop-j),np.diff(d['offset'][j:stop+1])); pair=owner*64+cats.astype(int); keys,link=np.unique(pair,return_inverse=True);buyer=keys//64;cat=keys%64
        other,same,s,o=profile(hf[buyer],hc[buyer],h[buyer]>=0,cat);groups=cat*16+np.minimum(s,3)*4+np.minimum(o,3)
        picked=np.full(len(keys),-1,int)
        for k in np.unique(groups):
            at=np.flatnonzero(groups==k)
            if k in donors:picked[at]=rng.choice(donors[k],len(at))
        for k,mat in slopes.items():
            name,source=k.split('_')
            if source=='real':pr=other if name=='other' else same
            else:
                pr=foreign[name][picked.clip(0)].astype('f4'); pr[picked<0]=0
            code=pr@mat
            out[k][sl]=np.einsum('ij,ij->i',code[link],xs)
    out.update(feed_id=np.repeat(d['feed'],np.diff(d['offset'])),item_id=d['item'],target=d['target'])
    path=WORK/'scores.parquet';pl.DataFrame(out).write_parquet(path);return path


def decomposition(scores,feed,y,item):
    st,ns=components(feed);order=np.lexsort((item,y,-scores.astype('f4'),feed));rank=np.empty(len(order),int);rank[order]=np.arange(len(order))-np.repeat(st,ns)+1
    ideal=np.r_[0.,np.cumsum(1/np.log2(np.arange(2,ns.max()+2)))]
    idcg=ideal[np.add.reduceat(y,st).astype(int)]
    contribution=y/np.log2(rank+1)/np.repeat(idcg,ns)
    return rank,contribution


def main():
    path=export();src=pl.read_parquet(path);raw,fit,anchor,bases,receipt=baselines()
    for k in ['feed_id','item_id','target']:np.testing.assert_array_equal(src[k].to_numpy(),raw[k].to_numpy())
    f,i,y,t=[raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']];st,ns=components(f)
    strong=bases['choice_release']; weights={};scores={'baseline':strong}
    for k in src.columns:
        if k not in ['feed_id','item_id','target']:
            sig=src[k].to_numpy();scores[k],weights[k]=calibration(strong.astype(float),sig,y,f,fit,st,ns)
    official=official_scorer();results={'weights':weights,'fit_feeds':int(np.unique(f[fit]).size),'waves':{}}
    for wave,s in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[s],i[s],y[s];starts,size=components(ff);old,con0=decomposition(strong[s],ff,yy,ii)
        deep=(old>30)&(yy>0);val={};stored={}
        for k,all_scores in scores.items():
            z=all_scores[s];r,con=decomposition(z,ff,yy,ii);nv,top=ranked_metrics(z,ff,ii,yy);diff=con-con0
            result=official(pl.DataFrame({'feed_id':ff,'target':yy,'score':z}))
            np.testing.assert_allclose(result['ndcg'],nv.mean(),atol=1e-12,rtol=0)
            np.testing.assert_allclose(nv,np.add.reduceat(con,starts),atol=1e-12,rtol=0)
            val[k]={'ndcg':float(nv.mean()),'delta':float(diff.sum()/len(size)),'deep_delta_contribution':float(diff[deep].sum()/len(size)),'other_delta_contribution':float(diff[~deep].sum()/len(size)),'deep_to_top10':int((deep&(r<=10)).sum()),'deep_to_top30':int((deep&(r<=30)).sum()),'deep_positives_improved':int((deep&(r<old)).sum()),'deep_positives_worsened':int((deep&(r>old)).sum()),'top10_positives_lost_to_deep':int(((old<=10)&(r>30)&(yy>0)).sum())}
            stored[k]=nv
        assert len(size)=={'early':2069,'late':4811}[wave]
        np.testing.assert_allclose(val['baseline']['ndcg'],receipt['waves'][wave]['metrics']['add_personal_vs_intrinsic']['ndcg'],rtol=0,atol=1e-12)
        results['waves'][wave]={'feed_count':len(size),'positives':int(yy.sum()),'baseline_deep_positives':int(deep.sum()),'metrics':val,'vs_wrong_user':{n:float((stored[n+'_real']-stored[n+'_donor']).mean()) for n in ['same','other']}}
    (HERE/'results.json').write_text(json.dumps(results,indent=2)+'\n');print({w:{k:round(v['delta'],7) for k,v in row['metrics'].items()} for w,row in results['waves'].items()},flush=True)

if __name__=='__main__':main()
