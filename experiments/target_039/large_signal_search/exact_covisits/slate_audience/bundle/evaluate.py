"""Fit from the oldest five thousand feeds and evaluate exact-pair likelihood and marginal ranks."""
import json

import numpy as np

from .model import HERE, STATE, Slate, fit, mixture, predict, replay
from ..model import metadata
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,official_scorer

METHODS=('independent','category','real','shuffled')


def reveal(sl,base,labels,item,mask,models):
    # One diagnostic query per revealed positive, averaged inside the original feed first.
    names=list(models);by={};ptr={}
    for name,(i,j,t) in sl.edges.items():
        groups=sl.group[i];ptr[name]=np.r_[0,np.bincount(groups,minlength=sl.groups).cumsum()];by[name]=(i,j,t)
    feed_results={k:[] for k in names}; matched_feeds={k:[] for k in names};counts={'feeds':0,'revealed_anchors':0,'matched_revealed_anchors':0,'directed_positive_pairs_with_decoy':0,'eligible_negative_comparisons':0}
    signals={'directed_pair_in_audience_graph':0, 'directed_pair_in_personal_graph':0, 'all_directed_positive_pairs':0}
    for g in np.flatnonzero(mask):
        begin=sl.start[g];n=sl.size[g];s=slice(begin,begin+n); yy=labels[s]; positive=np.flatnonzero(yy>0);q=len(positive)
        if q<2:continue
        counts['feeds']+=1;counts['revealed_anchors']+=q;signals['all_directed_positive_pairs']+=q*(q-1)
        cats=sl.cat[s];b=base[s].astype('f8');bins=sl.rank_bin[s];iid=item[s];disc=1/np.log2(np.arange(n-1)+2);ideal=disc[:q-1].sum()
        typ={};
        for z,(i,j,t) in by.items():
            a,h=ptr[z][g:g+2];A=i[a:h]-begin;B=j[a:h]-begin; matrix=np.zeros((n,n),'i1');matrix[A,B]=matrix[B,A]=t[a:h];typ[z]=matrix
        org=typ['real'][positive][:,positive];signals['directed_pair_in_audience_graph']+=int((org>0).sum());signals['directed_pair_in_personal_graph']+=int((org==2).sum())
        feed_records={k:[] for k in names};matched_records={k:[] for k in names}
        for anchor in positive:
            remain=np.flatnonzero(np.arange(n)!=anchor); other=positive[positive!=anchor];truth=yy[remain]; sets=[]
            for pos in other:
                neg=np.flatnonzero((yy==0)&(cats==cats[pos])&(bins==bins[pos]));
                if len(neg):sets.append((pos,neg))
            if len(sets):
                counts['matched_revealed_anchors']+=1;counts['directed_positive_pairs_with_decoy']+=len(sets);counts['eligible_negative_comparisons']+=sum(len(x) for _,x in sets)
            for name,(edge,theta) in models.items():
                t=typ[edge][anchor];logit=b+theta[0]*(cats==cats[anchor])+np.where(t>0,theta[t],0.)
                values=logit[remain];order=np.lexsort((iid[remain],truth,-values));vmax=values.max();ld=vmax+np.log(np.exp(values-vmax).sum())
                nd=float(truth[order]@disc/ideal);nll=float(ld-logit[other].mean());top=int(truth[order[0]])
                feed_records[name].append([nd,nll,top]);
                if sets:
                    auc=np.mean([np.mean((logit[pos]>logit[neg])+.5*(logit[pos]==logit[neg])) for pos,neg in sets]);matched_records[name].append(float(auc))
        for name in names:
            feed_results[name].append(np.mean(feed_records[name],axis=0));
            if matched_records[name]:matched_feeds[name].append(float(np.mean(matched_records[name])))
    result={}
    for name in names:
        nd,nll,top=np.mean(feed_results[name],axis=0);result[name]=dict(conditional_ndcg=float(nd),conditional_nll=float(nll),conditional_top1_positive=float(top),
                category_and_baseline_quintile_matched_auc=float(np.mean(matched_feeds[name])),matched_feeds=len(matched_feeds[name]))
    return dict(counts=counts,graphs=signals,models=result)


def main():
    d,b,train,_=make_baseline();f,i,t,y=(d[k] for k in ('f','i','t','y'));q=metadata('val'); assert np.array_equal(q['item_id'],i) and np.array_equal(q['feed_id'],f)
    sl=Slate(f,i,q['category_id'].to_numpy(),b);k=np.add.reduceat(y.astype('i4'),sl.start);old=train[sl.start]
    assert old.sum()==5006 and np.array_equal(train,old[sl.group]); assert (k>0).all()
    mass={g:sl.type_mass(sl.q,g) for g in sl.edges};counts={g:sl.type_mass(y.astype('f8'),g) for g in sl.edges}
    models={};priors={};frozen={};audits={}
    for family,strict in [('exactly_two',True),('all_multi',False)]:
        select=(k==2) if strict else k>=2;learn=old&select;rows={};prior=mixture(sl,k,old,strict)
        for name in METHODS:
            graph='shuffled' if name=='shuffled' else 'real';theta=np.zeros(3) if name=='independent' else fit(mass[graph],counts[graph],learn,[0] if name=='category' else [0,1,2]);rows[name]=(graph,theta)
            if name in ('real','shuffled'): audits[family+'_'+name]=replay(sl,graph,theta,1729 if strict else 1730)
        models[family]=rows;priors[family]=prior
        frozen[family]=dict(learn_feeds=int(learn.sum()),learn_actual_positive_pairs=int(np.sum(k[learn]*(k[learn]-1)//2)),theta={a:z[1].tolist() for a,z in rows.items()},prior_by_length=prior.tolist(),
                            observed_pair_count_by_state=counts['real'][learn].sum(0).astype('i8').tolist())
    (HERE/'frozen.json').write_text(json.dumps(dict(fit_feeds=int(old.sum()),length_bins=['<=50','51-119','>=120'],fit_time_max=int(t[train].max()),classes=['none/diffcat','none/samecat','shared/diffcat','shared/samecat','personal/diffcat','personal/samecat'],graph=sl.stats,models=frozen),indent=2)+'\n');print('frozen',frozen,flush=True)
    predictions={family:{name:predict(sl,priors[family],graph,theta) for name,(graph,theta) in rows.items()} for family,rows in models.items()};judge=official_scorer();result={}
    for wave,rowmask in [('calibration',d['prior']),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        gmask=rowmask[sl.start];assert np.array_equal(rowmask,gmask[sl.group]) and t[rowmask].min()>t[train].max(); yy=y[rowmask];ff=f[rowmask];ii=i[rowmask];kw=k[gmask];base=assess(b[rowmask],ff,ii,yy,judge); out={}
        for family,rows in models.items():
            pred={name:assess(predictions[family][name][rowmask],ff,ii,yy,judge) for name in rows};measures={}
            for name,(graph,theta) in rows.items():
                cur=pred[name]; rel=cur['ndcg']-base['ndcg'];ref=pred['category']; norm=(mass[graph]@np.exp(STATE@theta));target_theta=counts[graph]@(STATE@theta)
                # Average log probability of a random true pair for each actually multi-positive slate.
                multi=gmask&(k>=2); simple=(-2*np.add.reduceat(y*np.log(sl.q),sl.start)[multi]/k[multi]); nt=k[multi]*(k[multi]-1)/2
                loss=simple+np.log(norm[multi])-target_theta[multi]/nt
                measures[name]=dict(ndcg=float(cur['ndcg'].mean()),multi_ndcg=float(cur['ndcg'][kw>=2].mean()),delta_all=float(rel.mean()),delta_K1=float(rel[kw==1].mean()),delta_K2=float(rel[kw==2].mean()),delta_Kge2=float(rel[kw>=2].mean()),
                         multi_positive_pair_nll=float(loss.mean()),k2_positive_pair_nll=float(loss[k[multi]==2].mean()),vs_incumbent=compare(cur,base,yy),vs_category=compare(cur,ref,yy))
            out[family]=dict(marginals=measures,real_vs_shuffled=compare(pred['real'],pred['shuffled'],yy));
        diag=reveal(sl,b,y,i,gmask,models['all_multi']); out['conditional_revealed']=diag
        result[wave]=dict(feeds=int(gmask.sum()),multi_feeds=int((kw>=2).sum()),two_positive_feeds=int((kw==2).sum()),incumbent_ndcg=float(base['ndcg'].mean()),incumbent_multi_ndcg=float(base['ndcg'][kw>=2].mean()),**out)
        print(wave,{fam:[round(out[fam]['marginals'][m]['delta_all'],7) for m in METHODS] for fam in models},diag,flush=True)
    target=HERE/'results.json';temp=target.with_suffix('.partial');temp.write_text(json.dumps(dict(protocol='protocol.md',frozen='frozen.json',bruteforce_max_abs_error=audits,results=result),indent=2,allow_nan=False)+'\n');temp.replace(target)

if __name__=='__main__':main()
