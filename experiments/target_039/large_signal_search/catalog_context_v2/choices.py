"""Does shared source-catalog placement actually transfer outcomes between different item IDs?"""
import json
import numpy as np
import polars as pl

from .build import HERE,WORK,fold,load,BLOCK
from .evaluate import mapping,matched_checks
from ..catalog_demand.source import INVENTORY,prepare,propensity,code
from ..market.graph import RAW_VAL
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply,HERE as RELEASE
from ..choice_expert.evaluate import FIT_END,TUNE_END,components,official_scorer,ranked_metrics
from ..cross_category_audience.evaluate import combine


NAMES=('train_index','anonymous_id')
WIDTHS=(81_557_944,111_400_000)

def stage():
    files=sorted(json.loads(INVENTORY.read_text()).values());buyers=prepare(files);p=propensity(files,buyers)
    keys=buyers['feed_id']
    keep=['item_id','item_id__embedding_idx','category_id','pos','target','f4','f5']
    dense=[np.zeros((2,width//BLOCK+2,3),'f8') for width in WIDTHS]
    nobs=0
    for j,path in enumerate(files):
        z=(pl.scan_parquet(path).select('feed_id','user_id',*keep).filter(pl.col('feed_id').is_in(keys.implode()))
           .with_columns(pl.col('item_id').list.len().alias('n'),pl.col('pos').list.max().alias('last')).explode(keep)
           .filter((pl.col('item_id')>0)&(pl.col('item_id__embedding_idx')>=0)).collect())
        i,idx,y,u=[z[k].to_numpy() for k in ('item_id','item_id__embedding_idx','target','user_id')]
        expected=p[1-(u%2),code(z)]
        item_fold=fold(i);nobs+=len(i)
        for coords,T in zip((idx,i),dense):
            cell=item_fold*T.shape[1]+coords//BLOCK
            tmp=T.reshape(-1,3)
            for k,yw in enumerate([None,y,expected]):
                tmp[:,k]+=np.bincount(cell,weights=yw,minlength=len(tmp))
    source={'shards':len(files),'known_different_buyers':len(buyers),'offers':nobs,'positives':int(dense[0][:,:,1].sum()),
            'sum_predicted':float(dense[0][:,:,2].sum())}
    assert np.array_equal(dense[0].sum((0,1))[:2],dense[1].sum((0,1))[:2])
    for label,z in zip(NAMES,dense):np.save(WORK/(label+'-outcomes.npy'),z.astype('f4'))
    (HERE/'choice-source.json').write_text(json.dumps(source,indent=2)+'\n')

def signals(ids,ix,kind):
    T=np.load(WORK/(kind+'-outcomes.npy'))
    # Smooth fine and coarse neighborhood outcomes with the same 16 expected positives.
    f=1-fold(ids)
    coords=ix.clip(0) if kind=='train_index' else ids
    out=[]
    for width in [1,16,128]:
        padded=np.pad(T,((0,0),(0,(-T.shape[1])%width),(0,0)))
        table=padded.reshape(2,-1,width,3).sum(2)
        d=table[f,(coords//(BLOCK*width)).clip(0,table.shape[1]-1)]
        out.append(np.log((d[:,1]+16)/(d[:,2]+16)))
    return np.where((ix>=0)[:,None],np.column_stack(out),0)

def main():
    if not (HERE/'choice-source.json').exists() or any(not (WORK/(name+'-outcomes.npy')).exists() for name in NAMES):
        stage()
    raw,fit,_,base,_=baselines();k,old,recent=arrays('val')
    assert k.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    f,i,y,t=[raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    c=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id','item_id','category_id']).explode('item_id','category_id').sort('feed_id','item_id')
    assert c.select('feed_id','item_id').equals(raw.select('feed_id','item_id'))
    cat=c['category_id'].to_numpy()
    b=apply(base['choice_release'],old,recent,f,json.loads((RELEASE/'submission.json').read_text())['calibration'])
    _,ix,covered=mapping(i,load('id'),load('ix'))
    a=signals(i,ix,NAMES[0]);null=signals(i,ix,NAMES[1]);sc={'incumbent':b};wt={}
    # An interpretable scalar reads only the pre-specified fine-block ratio; the multiscale model is secondary.
    for sig,name in [(a,'actual'),(null,'sham')]:
        sig[covered]-=sig[covered&fit].mean(0)
        for short,add in [('fine',sig[:,0:1]),('all',sig)]:
            k=name+'_'+short
            sc[k],wt[k]=combine(b.astype('f8'),list(add.T),y,fit,f)
    judge=official_scorer();results={}
    for w,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        d={};fs=f[m];ii=i[m];yy=y[m];scores={k:v[m] for k,v in sc.items()}
        for k,v in scores.items():
            r,top=ranked_metrics(v,fs,ii,yy)
            assert abs(r.mean()-judge(pl.DataFrame(dict(feed_id=fs,target=yy,score=v)))['ndcg'])<1e-12
            if k=='incumbent':base_r,oldtop=r,top
            d[k]={'ndcg':float(r.mean()),'delta':float((r-base_r).mean()),
                  'top_fixed':int(((yy[top]>0)&(yy[oldtop]==0)).sum()),'top_lost':int(((yy[top]==0)&(yy[oldtop]>0)).sum())}
        results[w]={'models':d,'pairs':matched_checks(fs,cat[m],covered[m],yy,scores['incumbent'],scores)}
    (HERE/'choice-results.json').write_text(json.dumps({'source':json.loads((HERE/'choice-source.json').read_text()),'weights':wt,'waves':results},indent=2)+'\n')
    print(results,flush=True)
if __name__=='__main__':main()
