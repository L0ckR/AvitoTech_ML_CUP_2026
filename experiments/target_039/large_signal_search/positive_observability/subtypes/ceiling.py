"""Ceiling on identifiable mixed source menus; exhaustive late pairs, one vote per buyer."""
import numpy as np
from .data import SOURCE,WORK,write,Shard,parts,vectors,get_features
from .train import ARMS,NSTATIC,linear_features,measure


def at_order(y,order,discount):
    ideal=discount[:int(y.sum())].sum()
    return (y[order]@discount)/ideal if ideal>0 else 1.


def main(source=SOURCE,work=WORK,writer=write):
    # Only 263 early buyers were reachable, so protocol prescribes linear heads.
    models={arm:dict(np.load(work/f'{arm}.npz')) for arm in ARMS}
    ceilings={};rows=[];valscore={arm:[] for arm in ARMS}
    bank=vectors('train')
    for p in parts('train'):
        s=Shard('train',p);d=source/f'{p:03d}';status=np.load(d/'status.npy',mmap_mode='r')
        ctx=np.load(d/'context.npy',mmap_mode='r')
        one=np.add.reduceat(status==1,s.offset[:-1]);two=np.add.reduceat(status==2,s.offset[:-1])
        for tag,side in [('fit',1),('hold',2)]:
            valid=(ctx[:,6]==1)&(ctx[:,7]==side)
            if tag not in ceilings:ceilings[tag]={'eligible':0,'mixed':0,'any_order_bound_sum':0.,'all_ideal_from_position_sum':0.,
              'oracle_lift_absent_sum':0.,'oracle_lift_visible_sum':0.,'absent_lift_no_ranking_bound_sum':0.}
            out=ceilings[tag];out['eligible']+=int(valid.sum())
            for g in np.flatnonzero(valid&(one>0)&(two>0)):
                sl=slice(s.offset[g],s.offset[g+1]);sv=status[sl];y=s.target[sl].astype('i4');pos=s.pos[sl].astype('i4');ii=s.iid[sl]
                n=len(y);discount=1/np.log2(2+np.arange(n));k=int(y.sum());idcg=discount[:k].sum()
                order=np.lexsort((ii,y,pos));base=at_order(y,order,discount)
                out['mixed']+=1;out['any_order_bound_sum']+=1-discount[-k:].sum()/idcg
                out['all_ideal_from_position_sum']+=1-base
                m2=int(two[g]);out['absent_lift_no_ranking_bound_sum']+=(discount[:m2].sum()-discount[-m2:].sum())/idcg
                for code,key in [(1,'oracle_lift_visible_sum'),(2,'oracle_lift_absent_sum')]:
                    special=sv[order]==code
                    q=np.r_[order[special],order[~special]]
                    diff=at_order(y,q,discount)-base
                    assert diff>=-1.e-12
                    out[key]+=diff
                if tag!='hold':continue
                a=np.flatnonzero(sv==1);b=np.flatnonzero(sv==2);aa=np.repeat(a,len(b));bb=np.tile(b,len(a))
                cand=np.r_[a,b];x,_,cat=get_features(s,g,cand,bank)
                # One feed contains all its pairs and can still contribute only one independent buyer.
                for arm,m in models.items():
                    score=linear_features(x,cat,m['mean'],m['sd'],arm=='item')@m['w']
                    valscore[arm].extend((np.repeat(score[:len(a)],len(b))-np.tile(score[len(a):],len(a))).tolist())
                rows.extend(np.c_[np.full(len(aa),s.feed[g]),np.full(len(aa),s.uid[g]),s.cat[sl][aa]==s.cat[sl][bb],
                                  pos[aa]-pos[bb],np.full(len(aa),ctx[g,3])])
    for out in ceilings.values():
        for k,v in list(out.items()):
            if k.endswith('_sum'):out[k[:-4]]=v/out['eligible'];del out[k]
        out['positive_positive_exchange_gain']=0.
    z=np.array(rows);assert len(np.unique(z[:,1]))==len(np.load(work/'hold.npz')['uid'])
    qty={}
    for arm,delta in valscore.items():
        x=np.array(delta);rate=(x>0)+.5*(x==0)
        groups={'all':np.ones(len(z),bool),'same_category':z[:,2]!=0,'within10':abs(z[:,3])<=10,
                'same_category_within10':(z[:,2]!=0)&(abs(z[:,3])<=10),'less24h':z[:,4]<=86400,
                'less1h':z[:,4]<=3600,'confirmed_above':z[:,3]<0,'confirmed_below':z[:,3]>0}
        rec={}
        for name,sel in groups.items():
            uid=z[sel,1];ids,inv=np.unique(uid,return_inverse=True);counts=np.bincount(inv)
            rec[name]={'pairs':len(uid),'independent_buyers':len(ids),'pair_accuracy':float(rate[sel].mean()),
                       'buyer_equal_pair_accuracy':float(np.mean(np.bincount(inv,weights=rate[sel])/counts)),
                       'buyer_equal_log_loss':float(np.mean(np.bincount(inv,weights=np.logaddexp(0,-x[sel]))/counts))}
        qty[arm]=rec
    writer('ceiling',{'aligned_mixed_source_only':ceilings,'exhaustive_late_pairs_fixed_heads':qty})
    print(ceilings,[(k,v['all']) for k,v in qty.items()],flush=True)


if __name__=='__main__':main()
