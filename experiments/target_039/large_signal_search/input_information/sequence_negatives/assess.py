"""One hard four-way choice per temporally held-out buyer, all arms on identical observed rows."""
import numpy as np
from ...sequential_transducer.data import ROOT,vectors
from .stage import WORK,CUT,write

# uid,old_feed,new_feed,old_time,new_time,A,B,A_idx,B_idx,category,A_pos,B_pos,context[4],new_slot,is_cos85
WIDTH=18


def hash64(keys):
    x=np.asarray(keys,dtype='u8')
    x=x+np.uint64(0x9e3779b97f4a7c15)
    x=(x^(x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return x^(x>>np.uint64(31))


def pre_cut_buyers():
    users=[]
    for p in sorted((ROOT/'train').glob('[0-9][0-9][0-9]')):
        t=np.load(p/'timestamp.npy');u=np.load(p/'uid.npy')
        users.append(u[(t<CUT)&(u>0)])
    return np.unique(np.concatenate(users))


def cases(rows,near,earlyusers):
    # Every alternative in rows has source target=0 and belongs to the positive category.
    allowed=(rows[:,3]>=CUT) & ~np.isin(rows[:,0],earlyusers)
    if near:allowed &= rows[:,17]!=0
    part=rows[allowed]
    st=np.r_[0,np.flatnonzero(np.any(part[1:,[2,5]]!=part[:-1,[2,5]],axis=1))+1]
    end=np.r_[st[1:],len(part)]
    available=np.flatnonzero(end-st>=3)
    random=hash64(part[st[available],1].astype('u8')*np.uint64(2**32)+part[st[available],5].astype('u8'))
    order=np.lexsort((random,part[st[available],0]));pool=available[order]
    examples=pool[np.r_[True,np.diff(part[st[pool],0])!=0]]
    x=np.zeros((len(examples),3,WIDTH),'i4')
    for k,j in enumerate(examples):
        group=part[st[j]:end[j]]
        keep=np.lexsort((group[:,6],abs(group[:,10]-group[:,11])))[:3]
        x[k]=group[keep]
    return x,dict(qualified_target_occurrences=len(available),buyers_with_one_fixed_test=len(examples))


def controls(prior,head):
    pools={}
    for cat in np.unique(head[:,9]):
        for k in range(1,5):
            inds=np.flatnonzero((prior[:,9]==cat)&((prior[:,12:16]>=0).sum(1)==k))
            if len(inds):pools[(cat,k)]=inds
    n=(head[:,12:16]>=0).sum(1)
    alt=np.full((len(head),4),-1,'i4')
    keep=np.zeros(len(head),bool)
    choice=hash64(head[:,0].astype('u8')+np.uint64(918571))
    for j,r in enumerate(head):
        pool=pools.get((r[9],n[j]))
        if pool is None:continue
        i=pool[int(choice[j])%len(pool)]
        assert prior[i,0]!=r[0] and prior[i,4]<r[3]
        alt[j]=prior[i,12:16];keep[j]=True
    return alt,keep


def scores(bank,items,hist):
    out=np.empty((len(hist),4),'f4')
    for lo in range(0,len(hist),512):
        choices=items[lo:lo+512];history=hist[lo:lo+512]
        cur=bank[choices].astype('f4');past=bank[history.clip(0)].astype('f4')
        cur/=np.maximum(np.linalg.norm(cur,axis=-1,keepdims=True),1)
        past/=np.maximum(np.linalg.norm(past,axis=-1,keepdims=True),1)
        d=cur@past.transpose(0,2,1);d=np.where((history>=0)[:,None,:],d,-2.)
        out[lo:lo+len(history)]=d.max(2)
    return out


def summary(s,above):
    delta=s[:,0,None]-s[:,1:]; correct=(delta>0)+.5*(delta==0)
    exp=np.exp(8*(s-s.max(1,keepdims=True)));prob=exp[:,0]/exp.sum(1)
    first=s==s.max(1,keepdims=True)
    def mean(a):return float(np.mean(a)) if a.size else None
    return dict(cases=len(s),pairs=delta.size,pair_accuracy=mean(correct),above_pairs=int(above.sum()),
      accuracy_vs_alternative_logged_higher=mean(correct[above]),accuracy_vs_alternative_logged_lower=mean(correct[~above]),
      top1_fractional_ties=mean(first[:,0]/first.sum(1)),mean_log_probability=mean(np.log(prob)))


def main():
    r=np.memmap(WORK/'paired.bin','i4',mode='r').reshape(-1,WIDTH)
    all_cases=np.r_[0,np.flatnonzero(np.any(r[1:,[2,5]]!=r[:-1,[2,5]],axis=1))+1]
    prior=r[all_cases[(r[all_cases,4]<CUT)]]
    earlier=pre_cut_buyers();bank=vectors('train')
    results={}
    for key,near in [('same_category_position10',False),('same_category_cos85_position10',True)]:
        obs,note=cases(r,near,earlier);head=obs[:,0]
        alt,ok=controls(prior,head)
        items=np.column_stack([head[:,7],obs[:,:,8]])[ok]
        real=head[ok,12:16];fake=alt[ok]
        above=(obs[:,:,11]<obs[:,:,10])[ok]
        assert np.all(items>=0) and len(items)==len(np.unique(head[ok,0]))
        actual=scores(bank,items,real);sham=scores(bank,items,fake)
        u,v=(actual[:,0,None]>actual[:,1:]),(sham[:,0,None]>sham[:,1:])
        results[key]=dict(**note,real=summary(actual,above),sham=summary(sham,above),
                          real_wins_sham_loses=int((u&~v).sum()),sham_wins_real_loses=int((~u&v).sum()))
        bands=np.searchsorted([3600,86400,7*86400],head[ok,4]-head[ok,3])
        results[key]['fixed_cases_by_snapshot_gap']={}
        for b,name in enumerate(('up_to_1h','1h_to_24h','1d_to_7d','more_than_7d')):
            use=bands==b
            if use.any():
                results[key]['fixed_cases_by_snapshot_gap'][name]={'real':summary(actual[use],above[use]),'sham':summary(sham[use],above[use])}
            else:
                results[key]['fixed_cases_by_snapshot_gap'][name]={'cases':0}
        np.savez(WORK/(key+'.npz'),observed=obs[ok],matched_pre_history=fake,scores_real=actual,scores_sham=sham)
    write('choices.json',results);print(results,flush=True)
if __name__=='__main__':main()
