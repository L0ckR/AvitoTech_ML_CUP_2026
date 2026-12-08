"""Past uptake of an exact listing B when it replaced the predecessor A selected by the same buyer."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit
from .stage import HERE,WORK,EPOCH
from ..former_rivals.build import WORK as RIVALS
from ..conditional_audience.data import WORK as AUD
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import components,ranked_metrics,calibration,FIT_END,TUNE_END,BINS,transfer,official_scorer
from ..exact_covisits.recent.release import apply,arrays,depths,HERE as COV

BASE=['original_first_seen_age','past_exposures','last_three_days','total_substitution_offers','newer_substitutions',
      'newer_seen_both','newer_B_selected','newer_A_selected','repeated_exact_route','newer_verified','verified_B_selected']
EXTRA=['conditional_on_A_chosen','verified_conditional','repeated_route_conditional']
def nearest_reassignment(b,pos,day,oldpos,who,end):
    # Nanosecond hashes are not used; all conditional marginals for the exact new ID remain fixed.
    rng=np.random.default_rng(32751+end)
    order=np.lexsort((rng.random(len(b)),oldpos,day,pos//8,b))
    by=b[order];st=np.r_[0,np.flatnonzero(by[1:]!=by[:-1])+1];n=np.diff(np.r_[st,len(order)])
    # Rotating within a sorted set creates one wrap per item. Prefer pairs of nearby exposures to reduce distance.
    local=np.arange(len(order))-np.repeat(st,n)
    dest=order.copy();even=(local%2==0)&(local+1<np.repeat(n,n));ix=np.flatnonzero(even)
    dest[ix],dest[ix+1]=order[ix+1],order[ix]
    # For odd groups, rotate the last three so all non-singletons are reassigned.
    last=(st+n-1)[(n>=3)&(n%2==1)]
    dest[last-2],dest[last-1],dest[last]=order[last-1],order[last],order[last-2]
    match=np.empty(len(b),'i4');match[order]=dest
    assert np.array_equal(b,b[match]) and np.all((match==np.arange(len(b)))|(who!=who[match]))
    return match

class Bank:
    def __init__(self,events,end):
        self.end=end
        e=events.filter(pl.col('day')<=end)
        # The all-offer counts are learned before the query, while model inputs from age are censored at the same end.
        self.ids,idx=np.unique(e['new'].to_numpy(),return_inverse=True)
        idx=idx.astype('i4');sz=len(self.ids)
        def total(group,w=None):return np.bincount(idx[group],weights=w,minlength=sz)
        allrows=np.ones(len(e),bool)
        age=e['age_order'].to_numpy();visible=(e['vis_a'].to_numpy()>0)&(e['vis_b'].to_numpy()>0)
        group=age&visible
        show=np.flatnonzero(group)
        sub=e[show]
        b=sub['new'].to_numpy();old=sub['old'].to_numpy()
        a=sub['a'].to_numpy().astype(float);y=sub['b'].to_numpy().astype(float);bid=idx[show]
        key=(b.astype('u8')<<32)|old.astype('u8')
        _,ri,rn=np.unique(key,return_inverse=True,return_counts=True)
        rep=rn[ri]>=2
        third=(sub['vis_a'].to_numpy()==2)&(sub['vis_b'].to_numpy()==2)
        donor=nearest_reassignment(b,sub['pos_b'].to_numpy(),sub['day'].to_numpy(),sub['pos_a'].to_numpy(),sub['uid'].to_numpy(),end)
        def summa(where,w=None):return np.bincount(bid[where],weights=w,minlength=sz)
        measured=np.ones(len(a),bool)
        v=total(group)
        self.generic=np.column_stack([np.log1p(total(allrows)),np.log1p(total(age)),np.log1p(v),
            summa(measured,y)/(v+3),summa(measured,a)/(v+3),np.log1p(summa(rep)),np.log1p(summa(third)),summa(third,y[third])/(3+summa(third))]).astype('f4')
        def additional(a_old):
            out=[]
            for mask in [measured,third,rep]:
                N=summa(mask);tx=summa(mask,a_old[mask]);response=summa(mask,y[mask]);both=summa(mask,(a_old*y)[mask])
                excess=both-tx*response/np.maximum(N,1)
                # The opportunity and baseline response of B are held fixed even when N=1.
                value=excess/(3+tx)
                out.append(value)
            return np.column_stack(out).astype('f4')
        self.real=additional(a);self.sham=additional(a[donor])
        self.flags=np.column_stack([v>0, v>=2, summa(measured,a)>0, summa(measured,a*y)>0,
                      np.any(self.real!=0,axis=1),np.any(self.real!=self.sham,axis=1),summa(rep)>0,
                      summa(rep,(a*y)[rep])>0])
        self.audit=dict(end=end,all_rows=len(e),visible_newer_rows=len(sub),visible_newer_items=int((v>0).sum()),
            exact_id_matched_permuted_rows=int(np.sum(donor!=np.arange(len(a)))),A_selection_bits_changed=int(np.count_nonzero(a!=a[donor])),
            switched_items_in_primary=int(np.count_nonzero(self.real[:,0]!=self.sham[:,0])),
            buyers_both_chose=int(np.sum(a*y)),both_chose_on_a_recurring_route=int(np.sum((a*y)[rep])),
            both_chose_on_verified_recurring_route=int(np.sum((a*y)[rep&third])),
            items_with_any_recurring_route=int((summa(rep)>0).sum()),no_previous_days_after=end)
        self.first=np.load(WORK/'first_day.npy',mmap_mode='r')
        self.pop_ids=np.load(RIVALS/'ids.npy',mmap_mode='r');self.pop=np.load(RIVALS/'count.npy',mmap_mode='r')
    def values(self,items):
        unique,inv=np.unique(items,return_inverse=True)
        pos=np.searchsorted(self.ids,unique).clip(0,len(self.ids)-1)
        keep=self.ids[pos]==unique
        first=self.first[unique].astype('i4')
        age=np.where((first<=self.end)&(unique>0),self.end-first+1,0)
        d=np.searchsorted(self.pop_ids,unique).clip(max=len(self.pop_ids)-1)
        have=self.pop_ids[d]==unique
        pop=self.pop[d,:self.end+1].astype('f4')
        pop[~have]=0
        population=np.column_stack([np.log1p(age),np.log1p(pop.sum(1)),np.log1p(pop[:,-3:].sum(1))]).astype('f4')
        def take(data):
            ans=data[pos].copy();ans[~keep]=0
            return ans
        return {'common':np.column_stack([population,take(self.generic)])[inv],
                'real':take(self.real)[inv],'shuffled':take(self.sham)[inv],
                'flag':take(self.flags)[inv]}

def source_data(p,bank,days):
    s=p.filter(pl.col('day').is_in(days))
    # Structure and earlier coverage determine which observable decisive duel gets one vote for this buyer.
    n=len(s);win,loss=s['winner'].to_numpy(),s['loser'].to_numpy()
    values=bank.values(np.r_[win,loss]);ff=values['flag']
    ranges=ff[:n,0].astype('i1')+ff[n:,0].astype('i1')
    smaller=np.minimum(win,loss).astype('u8');larger=np.maximum(win,loss).astype('u8')
    sig=(smaller*np.uint64(0xb69710cf)+larger*np.uint64(0x3868ed73))%np.uint64(2**32)
    doc=s['doc'].to_numpy();order=np.lexsort((sig,np.abs(s['wp'].to_numpy()-s['lp'].to_numpy()),-ranges,doc))
    docs=doc[order];ix=order[np.r_[True,docs[1:]!=docs[:-1]]]
    assert len(set(doc[ix]))==len(ix)
    pos=np.column_stack([np.log1p(s['wp'].to_numpy())-np.log1p(s['lp'].to_numpy()),(s['wp'].to_numpy()-s['lp'].to_numpy())/8])
    xs={k:(v[ix]-v[n+ix]) for k,v in values.items() if k!='flag'}
    xs['common']=np.column_stack((pos[ix],xs['common']))
    xs['flags']=values['flag'][ix]|values['flag'][n+ix]
    xs['both']=values['flag'][ix]&values['flag'][n+ix]
    return xs

def fit(x,prior=None):
    offset=np.zeros(len(x)) if prior is None else prior
    scale=np.sqrt((x.astype(float)**2).mean(0)).clip(.015);v=x/scale
    def objective(w):
        z=offset+v@w
        return np.logaddexp(0.,-z).mean()+.025*(w@w),-(v.T@expit(-z))/len(z)+.05*w
    est=minimize(objective,np.zeros(v.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12})
    assert est.success
    return est.x/scale

def source(events,bank_class=Bank,output='source.json',base_names=BASE,extra_names=EXTRA,
           opportunity_name='replacement',last_flag='recurring_route'):
    roster=pl.read_parquet(AUD/'roster.parquet').sort('doc')
    who=pl.read_parquet(WORK/'transitions.parquet')['user_id']
    p=pl.read_parquet(RIVALS/'pairs.parquet').filter(~pl.col('doc').is_in(roster.filter(pl.col('user_id').is_in(who.implode()))['doc'].implode()))
    def get(end,days):
        bank=bank_class(events,end);return source_data(p,bank,days),bank.audit
    tr,atr=get(6,[8,9,10]);te,ate=get(10,[12,13,14])
    co=fit(tr['common']);other={n:fit(tr[n],tr['common']@co) for n in ['real','shuffled']}
    pred={'common':te['common']@co}
    for k,w in other.items():pred[k]=pred['common']+te[k]@w
    source={}
    for band,ids in [('all',np.ones(len(te['flags']),bool)),('one_'+opportunity_name,te['flags'][:,0]),(('both_entries' if opportunity_name=='entry' else 'both_'+opportunity_name+'s'),te['both'][:,0]),
                      ('nonzero_conditional',te['flags'][:,4]),('affected_by_permutation',te['flags'][:,5]),(last_flag,te['flags'][:,6])]:
        d={}
        for k,v in pred.items():
            w=v[ids];d[k]=dict(accuracy=float(((w>0)+.5*(w==0)).mean()),mean_logloss=float(np.logaddexp(0,-w).mean())) if len(w) else None
        source[band]=dict(pairs=int(ids.sum()),scores=d)
    report=dict(training_pairs=len(tr['flags']),held_pairs=len(te['flags']),training_bank=atr,held_bank=ate,
                features=base_names,additional=extra_names,ordinary_coefficients=co.tolist(),conditional_coefficients={k:v.tolist() for k,v in other.items()},held=source)
    (HERE/output).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Source',source,flush=True)
    return co,other

def evaluate(events,co,extra,bank_class=Bank,output='results.json',flag_labels=None):
    raw,fitmask,_,arch,_=baselines();f,i,y,t=[raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    k,o,n=arrays('val');assert k.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    base=apply(arch['choice_release'],o,n,f,json.loads((COV/'submission.json').read_text())['calibration'])
    end=14
    assert t.min()//86400-EPOCH>=end+1
    bank=bank_class(events,end);vals=bank.values(i);starts,length=components(f)
    sig={k:vals[k]@w for k,w in extra.items()}
    sig.update(common=vals['common']@co[2:],raw=vals['real'][:,0],raw_shuffled=vals['shuffled'][:,0],
               contrast=sig['real']-sig['shuffled'])
    scores={'base':base};cal={}
    for tag,v in sig.items():scores[tag],cal[tag]=calibration(base.astype(float),v,y,f,fitmask,starts,length)
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer();res={}
    labels=['observed_replacement','two_different_witnesses','old_selected','both_selected','nonzero_conditional','sensitive_to_sham','exact_route_recurred','both_selected_on_recurring_route']
    if flag_labels is not None:labels=flag_labels
    for wave,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[m],i[m],y[m];ss,nn=components(ff);nd={};top={};rank={}
        for tag,v in scores.items():
            z=v[m];nd[tag],top[tag]=ranked_metrics(z,ff,ii,yy);rank[tag]=depths(z,ff,ii,yy)
            np.testing.assert_allclose(nd[tag].mean(),judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=z)))['ndcg'],rtol=0,atol=1e-12)
        def delta(a,b):
            v=nd[a]-nd[b];yt,yt0=yy[top[a]],yy[top[b]]
            return dict(ndcg=float(nd[a].mean()),delta=float(v.mean()),target_length_weights=transfer(v,nn,bins),
                top_fixed=int(((yt>0)&(yt0==0)).sum()),top_lost=int(((yt==0)&(yt0>0)).sum()),
                deep_to_ten=int(((yy>0)&(rank[a]<=10)&(rank[b]>30)).sum()),ten_to_deep=int(((yy>0)&(rank[a]>30)&(rank[b]<=10)).sum()))
        coverage={}
        for j,name in enumerate(labels):
            z=vals['flag'][m,j]
            coverage[name]=dict(rows=int(z.sum()),feeds=int(np.logical_or.reduceat(z,ss).sum()),positives=int(yy[z].sum()),
                deep_positives=int(((yy>0)&z&(rank['base']>30)).sum()))
            if j in (0,4,5,6):
                oracle=base[m].copy()
                oracle[z&(yy>0)]=oracle.max()+1;oracle[z&(yy==0)]=oracle.min()-1
                v,_=ranked_metrics(oracle,ff,ii,yy)
                coverage[name]['perfect_labels_and_free_ranking_bound']=float((v-nd['base']).mean())
        res[wave]=dict(feeds=len(nn),base=float(nd['base'].mean()),coverage=coverage,
             versus_incumbent={a:delta(a,'base') for a in sig},versus_shuffled=delta('real','shuffled'))
        print(wave,res[wave]['versus_incumbent']['real'],coverage[labels[5]],flush=True)
    out=dict(calibration_feeds=int(np.unique(f[fitmask]).size),bank=bank.audit,calibration=cal,waves=res)
    (HERE/output).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    events=pl.read_parquet(WORK/'events.parquet')
    co,others=source(events);evaluate(events,co,others)
