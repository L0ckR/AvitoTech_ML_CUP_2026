"""Independent exact-ID memory, cohort masks, release reconstruction and tie-aware per-slate NDCG."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,VAL
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.data import WORK as BANK
from ..choice_expert.evaluate import FIT_END,TUNE_END,official_scorer

def groups(f):
    st=np.flatnonzero(np.r_[True,f[1:]!=f[:-1]]);return st,np.diff(np.r_[st,len(f)])

def reconstruct(base,extra,f,c):
    st,n=groups(f);x=[base.astype('f8')]
    for i,s in enumerate(extra):
        z=s.astype('f8');m=np.add.reduceat(z,st)/n
        x.append((z-np.repeat(m,n))/c['scale'][i])
    return (np.stack(x,axis=-1)@np.asarray(c['coef'],'f8')).astype('f4')

def slow_score(f,y,item,values):
    st,n=groups(f);out=[];ties=0
    discount=1/np.log2(np.arange(2,n.max()+2,dtype=float))
    for a,k in zip(st,n):
        sl=slice(a,a+k);val=values[sl].astype('f4');lab=y[sl];i=item[sl]
        order=sorted(range(k),key=lambda j:(-float(val[j]),int(lab[j]),int(i[j])))
        v=val[order];ties+=int(np.sum(v[:-1]==v[1:]));p=int(lab.sum());out.append(float(lab[order]@discount[:k]/discount[:p].sum()) if p else 1.)
    return np.array(out),ties

def unit(x):
    x=x.astype('f4');return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-8)

def check_memory(d,pairs,u,users,owner,item):
    ii=pairs['item_id'].to_numpy();ip=pairs['positive'].to_numpy();im=pairs['negative'].to_numpy()
    terms,inverse,counts=np.unique(ii,return_inverse=True,return_counts=True)
    mem=np.zeros((len(counts),2,128),'f4');rng=np.random.default_rng(36031);signs=rng.integers(0,2,size=len(ii))*2-1
    for j in range(0,len(ii),8192):
        sl=slice(j,j+8192);diff=unit(u[ip[sl]])-unit(u[im[sl]]);np.add.at(mem[:,0],inverse[sl],diff);np.add.at(mem[:,1],inverse[sl],diff*signs[sl,None])
    index=np.searchsorted(terms,item).clip(max=len(terms)-1);cover=terms[index]==item
    assert np.array_equal(cover,d['seen'].to_numpy())
    errs=[0.,0.];sample=np.flatnonzero(cover); archived=[d['real_id'].to_numpy(),d['sham_id'].to_numpy()]
    for arm,z in enumerate(archived):
        assert np.all(z[~cover]==0)
        for j in range(0,len(sample),4096):
            at=sample[j:j+4096];expect=np.einsum('ij,ij->i',mem[index[at],arm],users[owner[at]])/(counts[index[at]]+4);errs[arm]=max(errs[arm],float(np.max(abs(z[at]-expect))))
    assert max(errs)<3e-6
    return dict(training_pairs=len(ii),source_ids=len(terms),candidate_rows=len(item),covered_rows=len(sample),covered_flags_mismatched=0,max_exact_score_errors_real_and_sham=errs)

def main():
    rr,fitmask,_,b,_=baselines();f,i,y,t=[rr[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']]
    raw=pl.scan_parquet(str(VAL/'*.parquet')).select('feed_id','user_embedding','item_id','target').collect().sort('feed_id');check=raw.select('feed_id','item_id','target').explode('item_id','target').sort('feed_id','item_id');assert check.equals(rr.select(*check.columns).cast(check.schema))
    st,n=groups(f);assert np.array_equal(raw['feed_id'],f[st]);owner=np.repeat(np.arange(len(n)),n);users=unit(np.asarray(raw['user_embedding'].to_list(),'i1'))
    rec=json.loads((HERE/'results.json').read_text());release_receipt=json.loads((HERE.parent/'exact_covisits/recent/submission.json').read_text())
    keys,old,new=arrays('val');assert keys.equals(rr.select('feed_id','item_id').cast(keys.schema));p=pl.read_parquet(WORK/'pairs.parquet');ub=np.load(WORK/'buyers.npy',mmap_mode='r')
    limit=rec['stress_end'];judge=official_scorer()
    synth=slow_score(np.array([1,1,1,2]),np.array([1,0,1,0]),np.array([2,1,3,1]),np.ones(4,'f4'))[0];np.testing.assert_allclose(synth,[((1/np.log2(3))+.5)/(1+1/np.log2(3)),1.],rtol=0,atol=1e-12)
    out={}
    for bank in ['recent','lag']:
        z=pl.read_parquet(WORK/(bank+'-val.parquet'));assert z.select('feed_id','item_id').equals(keys)
        flags=(old,new) if bank=='recent' else tuple(np.fromfile(BANK/('lag-'+k)/'flags.bin','u1').reshape(-1,2)[:,0]>0 for k in ('old','recent'))
        base=reconstruct(b['choice_release'],flags,f,release_receipt['calibration'])
        pd=p if bank=='recent' else p.filter((pl.col('positive_t')<=limit)&(pl.col('negative_t')<=limit));memory=check_memory(z,pd,ub,users,owner,i)
        pred={'base':base};arr={k:z[k].to_numpy() for k in ['real_content','sham_content','real_id','sham_id']}
        inputs={'primary':[arr['real_content'],arr['real_id']],'control':[arr['sham_content'],arr['sham_id']],'general':[arr['real_content']],'exact':[arr['real_id']],'contrast':[arr['real_content']-arr['sham_content'],arr['real_id']-arr['sham_id']]}
        for name,inp in inputs.items():pred[name]=reconstruct(base,inp,f,rec['weights'][name])
        waves={}
        for w,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
            ff,ii,yy=f[m],i[m],y[m];slate=pl.DataFrame({'feed_id':ff,'target':yy});nd={};ties={}
            for k,v in pred.items():
                nd[k],ties[k]=slow_score(ff,yy,ii,v[m]);direct=judge(slate.with_columns(pl.Series('score',v[m])))
                np.testing.assert_allclose(nd[k].mean(),direct['ndcg'],atol=1e-12,rtol=0)
                expect=rec[bank][w]['base'] if k=='base' else rec[bank][w]['versus_baseline'][k]['ndcg'];np.testing.assert_allclose(nd[k].mean(),expect,rtol=0,atol=1e-12)
            waves[w]=dict(feeds=len(nd['base']),base_ndcg=float(nd['base'].mean()),primary_ndcg=float(nd['primary'].mean()),delta_to_base=float((nd['primary']-nd['base']).mean()),delta_to_sham=float((nd['primary']-nd['control']).mean()),adjacent_score_ties=ties,arms_reconstructed=list(pred))
        out[bank]=dict(memory=memory,waves=waves)
    out['calibration_groups']=int(np.unique(f[fitmask]).size)
    (HERE/'audit-scores.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main()
