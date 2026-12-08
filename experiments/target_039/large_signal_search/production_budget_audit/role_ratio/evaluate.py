"""Frozen additive, conditional-ratio and matched-history comparisons on the two official waves."""
import json
import numpy as np
import polars as pl
from ...sequential_transducer.context_readout.fit import make_baseline
from ...supervised_item_identity.trajectory_choice.intent_filter.fit import target_fit
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer
from ..stage import WORK as RAW
from .stage import WORK,HERE,save
from .ratio import fields,ratio
GRID=(0.,.25,.5,1.)

def main():
    d,b,old,prior=make_baseline();f,i,t,y,cal=[d[k] for k in ('f','i','t','y','prior')]
    p=np.load(WORK/'profile.npz');s=np.load(WORK/'scores.npz')
    terms=p['terms'];ii=np.searchsorted(terms,i)
    np.testing.assert_array_equal(terms[ii],i);keys=pl.read_parquet(RAW/'val'/'keys.parquet')
    assert np.array_equal(keys['feed_id'],f) and np.array_equal(keys['item_id'],i)
    # The production archive used unfiltered eight-shard histories. Use this map
    # only to attribute differences from its actual inputs, never to refit the candidate.
    archive=np.load(RAW/'replay8-counts.npz');ai=p['all_index']
    va,ha=archive['views'][ai],archive['history8_equivalent'][ai]
    before=np.load(RAW/'val'/'old8.npy')
    np.testing.assert_allclose(np.log1p(va),before[:,0],atol=1e-6,rtol=1e-7)
    np.testing.assert_allclose(np.log1p(ha),before[:,2],atol=1e-6,rtol=1e-7)
    fold=((terms.astype('u8')*np.uint64(11400714819323198485))>>np.uint64(62)).astype('i4')
    rarch=ratio(va,ha,fields(p),fold,627391)[0][ii]
    H,V=s['512_h'][ii].astype('f8'),s['512_v'][ii].astype('f8');h8,v8=s['8_h'][ii],s['8_v'][ii]
    xadd=np.column_stack((np.log1p(V/64),np.log1p(H/64),np.log1p((H+V)/64)))
    v512,sham,vold=[s[k][ii].astype('f8') for k in ['512_ratio','512_sham','8_ratio']]
    delta512=v512-vold;archchange=v512-rarch
    active=(V+H+ha[ii]+va[ii])>0
    cut=float(np.quantile(np.abs(archchange[old&active]),.75));big=active&(np.abs(archchange)>=cut)
    theta={};alpha={};grids={};judge=official_scorer()
    def learn(k,x,base):
        if x.ndim==1:x=x[:,None]
        theta[k]=target_fit(x[old].astype('f8'),base[old].astype('f8'),y[old],f[old])
        return x@theta[k]
    def ev(m,z,check=False):return assess((b[m].astype('f8')+z[m]).astype('f4'),f[m],i[m],y[m],judge if check else None)
    zero=np.zeros(len(i),'f8')
    def select(k,raw,anchor=zero):
        g=[float(ev(cal,anchor+a*raw)['ndcg'].mean()) for a in GRID]
        alpha[k]=GRID[int(np.argmax(g))];grids[k]=g
        return alpha[k]*raw
    rawadd=learn('additive',xadd,b);add=select('additive',rawadd)
    # Also fit simple volume alone, and source budgets on an equal footing.
    normal=learn('volume',np.log1p((H+V)/64),b);volume=select('volume',normal)
    simple=learn('ratio_standalone',v512,b);alone=select('ratio_standalone',simple)
    clean_base=b.astype('f8')+add
    rawR=learn('real',v512,clean_base);real=select('real',rawR,add)
    rawS=learn('sham',sham,clean_base);sh=select('sham',rawS,add)
    raw8=learn('strict8',vold,clean_base);r8=select('strict8',raw8,add)
    rawG=learn('gain_over_8',delta512,clean_base+r8);gain=select('gain_over_8',rawG,add+r8)
    fixedsham=alpha['real']*theta['real'][0]*sham
    stem={'base':zero,'volume':volume,'additive':add,'ratio_standalone':alone,'real':add+real,'sham':add+sh,'sham_same_coefficient':add+fixedsham,
          'strict8':add+r8,'gain_over_8':add+r8+gain,'raw_volume':normal,'raw_additive':rawadd,'raw_ratio_standalone':simple,
          'full_real_addition':add+rawR,'full_sham_addition':add+rawS,'full_sham_same_coefficient':add+theta['real'][0]*sham,
          'full_8_addition':add+raw8,'only_big_changes':add+real*big,'only_small_changes':add+real*~big,
          'only_big_full':add+rawR*big,'only_small_full':add+rawR*~big}
    save('frozen',dict(weights={k:w.tolist() for k,w in theta.items()},alpha=alpha,grid=grids,base_sha=prior['prior_sha256'],
          absolute_original8_ratio_change_old_q75_supported=cut,raw_8_used_for_attribution_only=True))
    result={}
    for wave,m in [('fit',old),('calibration',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        yy=y[m];st,n=components(f[m]);cmax=np.r_[0,(1/np.log2(np.arange(n.max())+2)).cumsum()][np.add.reduceat(yy,st).astype('i4')]
        ref={k:ev(m,z,True) for k,z in stem.items()}
        pairs=[(k,'base') for k in stem if k!='base']+[('real',k) for k in ['additive','sham','sham_same_coefficient','strict8']]+[
             ('full_real_addition',k) for k in ('additive','full_sham_addition','full_sham_same_coefficient','full_8_addition')]+[
             (k,'additive') for k in ('only_big_changes','only_small_changes','only_big_full','only_small_full')]+[('gain_over_8','strict8')]
        comp={a+'_vs_'+z:compare(ref[a],ref[z],yy) for a,z in pairs}
        def attribution(cur,base):
            up=ref[cur]['rank'];down=ref[base]['rank']
            v=yy*(1/np.log2(1.+up)-1/np.log2(1.+down))/np.repeat(cmax,n)
            hi=big[m]
            def calc(mask):
                u=mask&(yy>0)
                return dict(rows=int(mask.sum()),positives=int(u.sum()),positive_rank_improved=int(np.sum(u&(up<down))),
                 positive_rank_lost=int(np.sum(u&(up>down))),contribution=float(v[mask].sum()/len(st)))
            a=calc(hi);z=calc(~hi)
            np.testing.assert_allclose(a['contribution']+z['contribution'],compare(ref[cur],ref[base],yy)['delta'],atol=1e-12,rtol=0)
            return dict(large_change=a,other=z)
        coverage={}
        for k,mask in [('has_shown',V[m]>0),('has_history',H[m]>0),('both',(H[m]>0)&(V[m]>0)),
                       ('candidates_newly_supported',((V[m]+H[m])>0)&((h8[m]+v8[m])==0)),('large_original8_difference',big[m])]:
            coverage[k]=dict(rows=int(mask.sum()),positives=int((mask&(yy>0)).sum()),feeds=int(np.maximum.reduceat(mask,st).sum()))
        result[wave]=dict(feeds=len(st),rows=len(yy),positives=int(yy.sum()),base=float(ref['base']['ndcg'].mean()),
            ndcg={k:float(v['ndcg'].mean()) for k,v in ref.items()},compared=comp,covered=coverage,
            large_8_difference_attribution=dict(selected=attribution('real','additive'),full=attribution('full_real_addition','additive')))
        print(wave,{k:round(comp[k]['delta'],7) for k in ['real_vs_base','real_vs_additive','real_vs_sham_same_coefficient','full_real_addition_vs_additive','raw_ratio_standalone_vs_base','raw_additive_vs_base']},flush=True)
    save('results',dict(waves=result))
if __name__=='__main__':main()
