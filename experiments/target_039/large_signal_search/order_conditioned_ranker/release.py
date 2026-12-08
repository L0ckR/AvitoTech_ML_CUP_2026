"""Release the fixed negative, old-OOF standardized-minus-logged score only for length 120+."""
import json
import tempfile
import numpy as np
import polars as pl
from evaluate import write_submission
from .stage import HERE,WORK,FEAT,FEATURES
from .evaluate import source_scores
from ..choice_expert.evaluate import components,centered,ranked_metrics,FIT_END,TUNE_END
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import apply,arrays,OUT as PUBLIC,choice
from ..exact_covisits.release.submit import reconstruct_choice
from ..exact_covisits.recent.impact.measure import TEST,PUBLIC_LAST
from ..market_calendar.weekend.roster import HERE as ROSTERS
import hashlib

KEYS=['feed_id','item_id']
OUT=HERE/'submission-choice-covisits-order-shift-120plus.parquet'

def calibrated(base,shift,st,n,weights):
    v=centered(shift.astype(float),st,n)/weights['scale']
    return (weights['base']*base.astype(float)+weights['expert']*v).astype('f4')

def gate(base,shift,st,n,weights):
    use=np.repeat(n>=120,n);value=base.copy()
    value[use]=calibrated(base,shift,st,n,weights)[use]
    np.testing.assert_array_equal(value[~use].view('u4'),base[~use].view('u4'))
    assert np.isfinite(value).all()
    return value

def replay(report,weights,parent):
    raw,fit,_,arch,_=baselines()
    f,i,y,t=[raw[c].to_numpy() for c in ['feed_id','item_id','target','timestamp']]
    st,n=components(f); k,o,r=arrays('val');assert k.cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    base=apply(arch['choice_release'],o,r,f,parent['calibration'])
    keys=pl.read_parquet(WORK/'val-keys.parquet')
    assert keys.cast(raw.select(keys.columns).schema).equals(raw.select(keys.columns))
    cache=np.load(WORK/'val-scores.npz')
    q=pl.read_parquet(str(FEAT/'val/*.parquet'),columns=[*KEYS,*FEATURES]).filter(pl.col('feed_size')>=120).sort(KEYS)
    scores=source_scores(q,['real'])
    long=np.repeat(n>=120,n)
    assert q.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.filter(long).select(KEYS))
    for typ,v in scores.items():np.testing.assert_array_equal(v.view('u4'),cache[typ][long].view('u4'))
    pred=gate(base,cache['real_random']-cache['real_logged'],st,n,weights)
    waves={}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask];s,nn=components(ff);pick=nn>=120
        nd,top=ranked_metrics(pred[mask],ff,ii,yy);nd0,old=ranked_metrics(base[mask],ff,ii,yy);dz=nd-nd0
        assert np.all(dz[~pick]==0)
        expected=report['waves'][wave]['comparisons']['real_shift_vs_incumbent']['lengths']['long']
        np.testing.assert_allclose(dz[pick].mean(),expected,atol=1e-12,rtol=0)
        waves[wave]=dict(feeds=len(nn),long_feeds=int(pick.sum()),NDCG=float(nd.mean()),delta_all=float(dz.mean()),delta_long=float(dz[pick].mean()),
                    first_fixed=int(((yy[top]>0)&(yy[old]==0)).sum()),first_lost=int(((yy[top]==0)&(yy[old]>0)).sum()))
    return waves

def change(b,v,f,ii,st,n,mask):
    # Provide both a reproducible item-ID tie-break and the exact weak order (ties included).
    orig=np.lexsort((ii,-b,f));now=np.lexsort((ii,-v,f))
    ranks_changed=np.logical_or.reduceat(orig!=now,st)
    def ties(score,order):
        flat=np.r_[False,(f[order][1:]==f[order][:-1])&(score[order][1:]==score[order][:-1])]
        return flat,np.add.reduceat(flat.astype('i4'),st)
    tb,ob=ties(b,orig);tv,nv=ties(v,now)
    weak=ranks_changed|np.logical_or.reduceat(tb!=tv,st)
    return dict(feeds=int(mask.sum()),rows=int(n[mask].sum()),long_feeds=int(((n>=120)&mask).sum()),long_rows=int(n[(n>=120)&mask].sum()),
            changed_ranked_lists=int((ranks_changed&mask).sum()),changed_weak_orders=int((weak&mask).sum()),
            changed_first=int(((orig[st]!=now[st])&mask).sum()),
            changed_first10_set=int(sum(set(orig[j:j+min(10,m)])!=set(now[j:j+min(10,m)]) for j,m in zip(st[mask],n[mask]))),
            ties_base_adjacent=int(ob[mask].sum()),ties_final_adjacent=int(nv[mask].sum()),feeds_with_final_ties=int(((nv>0)&mask).sum()),
            changed_float32=int(((b.view('u4')!=v.view('u4'))&np.repeat(mask,n)).sum()))

def main():
    report=json.loads((HERE/'results.json').read_text());w=report['weights']['real_shift']
    assert report['calibration_feeds']==7533 and w['expert']<0
    parent=json.loads((PUBLIC.parent/'submission.json').read_text())
    assert choice.digest(PUBLIC)==parent['sha256']
    val=replay(report,w,parent)
    k,b,st,n,_=reconstruct_choice()
    f,i=(k[key].to_numpy() for key in KEYS)
    kk,old,new=arrays('test');assert kk.cast(k.schema).equals(k)
    b=apply(b,old,new,f,parent['calibration'])
    saved=pl.read_parquet(PUBLIC).sort(KEYS)
    assert saved.select(KEYS).equals(k) and saved['score'].to_numpy().dtype==np.float32
    np.testing.assert_array_equal(b.view('u4'),saved['score'].to_numpy().view('u4'))
    metadata=pl.read_parquet(str(TEST/'*.parquet'),columns=['feed_id','timestamp']).sort('feed_id')
    np.testing.assert_array_equal(metadata['feed_id'],f[st])
    pub=metadata['timestamp'].to_numpy()<=PUBLIC_LAST
    roster=json.loads((ROSTERS/'roster.json').read_text())['test_pub']
    fh=hashlib.sha256(np.sort(f[st][pub]).astype('<i4').tobytes()).hexdigest()
    assert pub.sum()==8580 and n[pub].sum()==888896 and fh==roster['sha256_sorted_feed_ids_int32_le']
    d=pl.read_parquet(str(FEAT/'test/*.parquet'),columns=[*KEYS,*FEATURES]).sort(KEYS)
    assert d.select(KEYS).cast(k.schema).equals(k)
    populated=np.repeat(n>=120,n);q=d.filter(populated)
    pred=source_scores(q,['real']);shift=np.zeros(len(b),'f4');shift[populated]=pred['real_random']-pred['real_logged']
    value=gate(b,shift,st,n,w)
    assert len(b)==2904806 and len(st)==28595
    with tempfile.NamedTemporaryFile(dir=HERE,suffix='.parquet',delete=False) as handle:
        from pathlib import Path
        temp=Path(handle.name)
    try:
        write_submission(k.with_columns(pl.Series('score',value)),choice.TEMPLATE,temp)
        returned=pl.read_parquet(temp);template=pl.read_parquet(choice.TEMPLATE)
        assert returned.schema==choice.SCHEMA==template.schema and returned.select(KEYS).equals(template.select(KEYS))
        assert returned.select(pl.struct(KEYS).n_unique()).item()==returned.height
        bits=returned.sort(KEYS)['score'].to_numpy().view('u4')
        np.testing.assert_array_equal(bits,value.view('u4'))
        np.testing.assert_array_equal(bits[~populated],b[~populated].view('u4'))
        temp.replace(OUT)
    finally:temp.unlink(missing_ok=True)
    result=dict(file=OUT.name,sha256=choice.digest(OUT),parent_file=PUBLIC.name,parent_sha256=parent['sha256'],
                parent_public=0.3727161009,proposed_public=None,template_sha256=choice.digest(choice.TEMPLATE),
                policy_quantiles_sha256=choice.digest(WORK/'quantiles.npy'),model_sha256=choice.digest(WORK/'real.cbm'),
                calibration_feeds=7533,weights=w,zero_bitwise_mismatches_in_parent_reconstruction=True,
                preserved_short_medium_row_bits=int((~populated).sum()),finite_rows=int(np.isfinite(value).sum()),
                public_roster_sha256=fh,validation_replay=val,
                test=change(b,value,f,i,st,n,np.ones(len(n),bool)),public=change(b,value,f,i,st,n,pub))
    (HERE/'submission.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
if __name__=='__main__':main()
