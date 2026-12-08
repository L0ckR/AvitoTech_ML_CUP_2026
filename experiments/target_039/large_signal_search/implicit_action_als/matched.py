"""One real offered positive/negative pair per feed, selected independently of the collaborative models."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,VAL
from ..choice_expert.evaluate import components,centered,FIT_END,TUNE_END
from ..organic_choices.evaluate import baselines
def h32(x):
    mask=0xffffffff;x&=mask;x=((x^(x>>16))*0x7feb352d)&mask;x=((x^(x>>15))*0x846ca68b)&mask;return x^(x>>16)
def choose(f,it,cat,base,y,no,joint):
    st,sz=components(f);o=np.lexsort((it,-base,f))
    dest={k:[] for k in ['all','nohit','common_factors','nohit_common_factors']}
    for a,n in zip(st,sz):
        ix=o[a:a+n];selected={}
        for i in np.nonzero(y[ix]>0)[0]:
            p=ix[i]
            for j in range(max(0,i-3),min(n,i+4)):
                b=ix[j]
                if y[b]>0 or cat[b]!=cat[p] or base[p]==base[b]:continue
                x0,x1=sorted((int(it[p]),int(it[b])));key=(abs(i-j),h32(int(f[p])^h32(x0)^h32(233*x1)),x0,x1)
                for k,ok in [('all',True),('nohit',no[p] and no[b]),('common_factors',joint[p] and joint[b]),('nohit_common_factors',joint[p] and joint[b] and no[p] and no[b])]:
                    if ok and (k not in selected or key<selected[k][0]):selected[k]=(key,p,b)
        for k,(key,p,b) in selected.items():dest[k].append((p,b,key[0]))
    return {k:np.array(v,dtype='i4') for k,v in dest.items()}
def summary(rows,scores):
    p,b,d=rows.T;s={k:np.sign(v[p].astype('f8')-v[b].astype('f8')) for k,v in scores.items()}
    def compare(a,ref):
        aa,bb=s[a],s[ref]
        return dict(win=int(((aa>0)&(bb<0)).sum()),loss=int(((aa<0)&(bb>0)).sum()),
                    model_wins_reference_ties=int(((aa>0)&(bb==0)).sum()),model_loses_reference_ties=int(((aa<0)&(bb==0)).sum()),
                    model_ties_reference_wins=int(((aa==0)&(bb>0)).sum()),model_ties_reference_loses=int(((aa==0)&(bb<0)).sum()))
    comps=[('als','base'),('svd','base'),('als','als_sham'),('svd','svd_sham'),('als','svd'),
           ('als_blend','base'),('svd_blend','base'),('als_blend','als_sham_blend'),('svd_blend','svd_sham_blend')]
    return dict(feeds=len(rows),rank_gap_1_2_3=np.bincount(d,minlength=4)[1:].tolist(),
                scores={k:dict(correct=int((v>0).sum()),incorrect=int((v<0).sum()),ties=int((v==0).sum()),accuracy=float(((v>0)+.5*(v==0)).mean())) for k,v in s.items()},
                contrasts={a+'_to_'+b:compare(a,b) for a,b in comps})
def main():
    d=np.load(WORK/'matched-scores.npz')
    frame=pl.read_parquet(str(VAL/'*.parquet'),columns=['feed_id','item_id','category_id']).explode('item_id','category_id').sort('feed_id','item_id')
    y=d['target'];f=d['feed'];it=d['item'];t=d['time'];cat=frame['category_id'].to_numpy()
    assert np.array_equal(frame['feed_id'],f) and np.array_equal(frame['item_id'],it)
    raw,fit,_,_,_=baselines();assert np.array_equal(raw['target'],y)
    base=d['base'];no=d['nohit'];joint=d['joint'];mask=no&d['covered'];st,n=components(f)
    w=json.loads((HERE/'results.json').read_text())['weights']
    scores={'base':base,'als':d['als'],'als_sham':d['sham'],'svd':d['svd'],'svd_sham':d['svd_sham']}
    for tag in ['als','svd','als_sham','svd_sham']:
        sc=scores[tag];count=np.add.reduceat(mask.astype('i4'),st)
        avg=np.add.reduceat(np.where(mask,sc,0.).astype('f8'),st)/count.clip(1)
        v=np.where(mask,sc-np.repeat(avg,n),0.);v=centered(v,st,n)
        src=tag.split('_')[0];coef=w[src+'_nohit']
        scale=v[fit].std().clip(.0001)
        if tag==src:np.testing.assert_allclose(scale,coef['scale'],rtol=1e-7)
        # Same signed real coefficient for the matched-degree null; only its OOF input variance is used.
        scores[tag+'_blend']=(coef['base']*base+coef['expert']*v/scale).astype('f4')
    out={}
    for wave,use in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        rr=choose(f[use],it[use],cat[use],base[use],y[use],no[use],joint[use])
        for r in rr.values():
            a,b,_=r.T;assert np.array_equal(f[use][a],f[use][b]) and len(np.unique(f[use][a]))==len(r)
            assert (y[use][a]>0).all() and (y[use][b]==0).all() and np.array_equal(cat[use][a],cat[use][b])
        out[wave]={k:summary(r,{s:v[use] for s,v in scores.items()}) for k,r in rr.items()}
    (HERE/'matched-official.json').write_text(json.dumps(out,indent=2)+'\n')
    for wave,ww in out.items():
        for seg in ['common_factors','nohit_common_factors']:
            k=ww[seg];print(wave,seg,k['feeds'],[(s,q['win'],q['loss']) for s,q in k['contrasts'].items()],flush=True)
if __name__=='__main__':main()
