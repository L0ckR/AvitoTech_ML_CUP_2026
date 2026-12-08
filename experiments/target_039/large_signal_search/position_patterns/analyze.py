"""Evaluate cross-buyer occupancy patterns independently of click labels and position teacher."""
import json
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.special import gammaln
from scipy.stats import rankdata
from .extract import WORK,HERE,CUT,WIDTH

META='/tmp/avito-regime-signature-20261120.parquet'


def auc(a,b):
    v=np.r_[a,b]; r=rankdata(v); return float((r[:len(a)].mean()-(len(a)+1)/2)/len(b))


def key(bits):
    return np.ascontiguousarray(bits).view('V'+str(bits.shape[1])).flatten()


def collisions(ref,query):
    u,n=np.unique(key(ref),return_counts=True);q=key(query);i=u.searchsorted(q).clip(max=len(u)-1);return np.where(u[i]==q,n[i],0)


def trade(bits,group,rng):
    # Pair rows with identical row total and identical last two slots. Redistribute private slots
    # equally; all three row constraints and empirical column margins remain exact within each cell.
    out=bits.copy();x=np.arange(WIDTH);changed=np.zeros(len(bits),bool)
    for _ in range(3):
        o=np.lexsort((rng.random(len(group)),group));g=group[o];first=np.maximum.accumulate(np.where(np.r_[True,g[1:]!=g[:-1]],np.arange(len(g)),0));rows=np.flatnonzero(((np.arange(len(g))-first)%2==1));a,b=o[rows],o[rows-1]
        for s in range(0,len(a),2048):
            l,r=a[s:s+2048],b[s:s+2048];left,right=[np.unpackbits(out[j],axis=1,bitorder='little')[:,:WIDTH].astype(bool) for j in (l,r)]
            same=left&right;d=left^right;count=d.sum(1);assert not np.any(count%2)
            scores=rng.random(d.shape,dtype='f4');scores[~d]=2;order=np.argsort(scores,axis=1,kind='stable');rr,cc=np.where(x<count[:,None]//2);sample=np.zeros_like(d);sample[rr,order[rr,cc]]=1
            out[l]=np.packbits(same|sample,axis=1,bitorder='little');out[r]=np.packbits(same|(d&~sample),axis=1,bitorder='little')
    changed=np.any(out!=bits,axis=1);return out,changed


def matched(d,low='select',keys=('n','last','lastgap')):
    keys=list(keys);d=d.with_columns(pl.col('feed').hash(seed=773655).rank('ordinal').over(keys+[low]).alias('idx'))
    return d.filter(low).join(d.filter(~pl.col(low)),on=keys+['idx'],suffix='_ctrl',validate='1:1')


def main():
    with np.load(WORK/'raw.npz') as pack: z={k:pack[k] for k in pack.files}
    f,u,t,n,last,sec=[z[k] for k in ('feed','uid','time','n','last','second')]
    known=np.flatnonzero(u>0);order=known[np.lexsort((f[known],t[known],u[known]))];idx=order[np.r_[True,u[order[1:]]!=u[order[:-1]]]]
    early=idx[t[idx]<CUT];held=idx[t[idx]>=CUT];assert not np.intersect1d(u[early],u[held]).size
    holes=sec-(n-2); log_choices=gammaln(sec+1)-gammaln(holes+1)-gammaln(n-1)
    group=((n*301+last)*301+sec).astype('i8');rng=np.random.default_rng(9275);traded,changed=trade(z['bits'][held],group[held],rng)
    actual=collisions(z['bits'][early],z['bits'][held]);uniform=collisions(z['bits'][early],z['null_bits'][held]);sw=collisions(z['bits'][early],traded)
    exact={}
    for name,mask in [('all',np.ones(len(held),bool)),('nontrivial',holes[held]>0),('over_1000_possible',log_choices[held]>np.log(1000)),('over_1m_possible',log_choices[held]>np.log(10**6)),('changed_by_trade',(log_choices[held]>np.log(1000))&changed)]:
        exact[name]={'n':int(mask.sum()),'changed_by_trade':float(changed[mask].mean()),'observed_hit':float((actual[mask]>0).mean()),'uniform_hit':float((uniform[mask]>0).mean()),'slot_margin_trade_hit':float((sw[mask]>0).mean()),'observed_seen_5':float((actual[mask]>=5).mean())}
    # Train with equal natural/simulated examples, binary model receives only occupancy shape statistics.
    train=early[(holes[early]>=2)&(n[early]>=5)];x,xn=z['x'],z['xn']
    model=lgb.train(dict(objective='binary',num_leaves=15,num_threads=3,num_iterations=100,min_data_in_leaf=180,learning_rate=.065,verbosity=-1,deterministic=True,force_col_wise=True),lgb.Dataset(np.concatenate([x[train],xn[train]]),label=np.r_[np.ones(len(train)),np.zeros(len(train))]))
    p=model.predict(x,num_threads=3); pnull=model.predict(xn[held],num_threads=3); eligible=(holes[held]>=2)&(n[held]>=5)
    result=dict(raw_feeds=len(f),known_unique=len(idx),fit=int(len(train)),cut=CUT,earlier=len(early),later=len(held),exact=exact,
                holdout_sim_auc=auc(p[held][eligible],pnull[eligible]),held_with_two_gaps=int(eligible.sum()))
    # Use a fixed <=0.40 threshold in the equal-prior mask-shape classifier. Report equally-sized mid/upper strata as sensitivity.
    d=pl.DataFrame({k:z[k] for k in ('feed','uid','time','n','last','second','rank_bias','pos_count','interior_bias_sum','interior_pos','last_positive','second_positive','has_first_positive')}).with_columns(pl.Series('shape',p),pl.Series('holes',holes),(pl.col('last')-pl.col('second')).alias('lastgap'))
    d=d.filter(pl.col('feed').is_in(f[idx].tolist())&(pl.col('n')>=5)&(pl.col('holes')>=2))
    teacher=pl.read_parquet(META,columns=['feed_id','central80','rho','observed_pit','added']).rename({'feed_id':'feed'});assert teacher['feed'].n_unique()==len(teacher)
    d=d.join(teacher,on='feed',how='left',validate='1:1');d.write_parquet(WORK/'gate.parquet')
    late=d.filter(pl.col('time')>=CUT);report={}
    for thresh in (.3,.4,.5):
        gate=late.with_columns((pl.col('shape')<=thresh).alias('select'));report[str(thresh)]={}
        for band,scope in [('all',pl.lit(True)),('short',pl.col('n')<=50),('mid',pl.col('n').is_between(51,119)),('long',pl.col('n')>=120)]:
            a=gate.filter(scope);g=a.filter('select');pos={};teacher_report={}
            for side,df,out in [('position',a,pos),('teacher',a.drop_nulls('central80'),teacher_report)]:
                m=matched(df);out['n_pairs']=len(m)
                if not len(m):continue
                for k in (('rank_bias','has_first_positive','last_positive','second_positive','pos_count') if side=='position' else ('central80','rho','observed_pit')):
                    out[k]=[float(m[k+h].mean()) for h in ('','_ctrl')]
                if side=='position':out['interior_bias']=[float(m['interior_bias_sum'+h].sum()/m['interior_pos'+h].sum()) for h in ('','_ctrl')]
            report[str(thresh)][band]=dict(total=len(a),select=len(g),pos=pos,teacher=teacher_report)
    dups=pl.read_parquet(sorted(WORK.glob('duplicated-*.parquet')))
    result['raw_feeds_including_duplicate_positions']=len(f)+len(dups)
    result['excluded_duplicate_positions']={'feeds':len(dups),'candidates':dups['pos'].list.len().sum(),'excess_slots':dups['pos'].list.len().sum()-dups['pos'].list.n_unique().sum()}
    result['composition']=report
    (HERE/'shape.json').write_text(json.dumps(result,indent=2)+'\n');print('held',result['holdout_sim_auc'],'exact',exact['over_1000_possible'],'primary',report['0.4']['all'],flush=True)

if __name__=='__main__':main()
