"""Replay prospective targets and both controls against raw dated snapshots, independently of data.py."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from .stage import WORK,EXISTING
from ..market.graph import RAW_VAL,RAW_TRAIN

HERE=Path(__file__).resolve().parent
H=['history__item_id','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source']
S=['item_id','item_id__embedding_idx','category_id','pos','target']
CUT=1789689600


def anchored_events(a,b):
    before=list(zip(a[H[0]],a[H[3]],a[H[4]],strict=True));after=list(zip(b[H[0]],b[H[3]],b[H[4]],strict=True))
    assert len(before)>=8 and len({i for i,_,_ in before[:8] if i>0})>=3
    hits=[k for k in range(len(after)-7) if after[k:k+8]==before[:8]]
    assert len(hits)==1
    previously=set(a[H[0]]);seen=set();shown=set(a['item_id']);valid=[]
    for k in range(hits[0]-1,-1,-1):
        it,et,source=after[k];v=b[H[1]][k];c=b[H[2]][k]
        if it<=0 or it in seen or it in previously:continue
        seen.add(it)
        if et==source==1 and it not in shown and v>=0 and c>0:valid.append((it,v,c,k))
    overlap=min(len(before),len(after)-hits[0]);after_tail=after[hits[0]:hits[0]+overlap]
    common=next((j for j,(x,y) in enumerate(zip(after_tail,before[:overlap])) if x!=y),overlap)
    return valid,seen,hits[0],int(after_tail==before[:overlap]),overlap,common


def snapshots(files,d,rows):
    # Get *all* metadata for the chosen buyers, independently establishing the consecutive, shortest, unambiguous pair.
    buyers=pl.Series(np.unique(np.r_[d['uid'][rows],d['donor_uid'][rows]]));
    m=(pl.scan_parquet(files).select('user_id','timestamp','feed_id').filter(pl.col('user_id').is_in(buyers.implode())).collect()
       .sort('user_id','timestamp','feed_id'))
    by_uid={}
    for g in m.partition_by('user_id',maintain_order=True):
        t=g['timestamp'].to_numpy(); ff=g['feed_id'].to_numpy(); cnt=Counter(t);eligible=[]
        for i in range(len(t)-1):
            gap=int(t[i+1]-t[i]);
            if 0<gap<=72*3600 and cnt[t[i]]==cnt[t[i+1]]==1 and (t[i]>=CUT)==(t[i+1]>=CUT):eligible.append((gap,int(t[i]),int(ff[i]),int(ff[i+1])))
        assert eligible;by_uid[g['user_id'][0]]=min(eligible)
    ids=pl.Series(np.unique([idx for pair in by_uid.values() for idx in pair[2:]]));
    r=(pl.scan_parquet(files).select('user_id','timestamp','feed_id','user_embedding',*H,*S)
       .filter(pl.col('feed_id').is_in(ids.implode())).collect());lookup={v['feed_id']:v for v in r.iter_rows(named=True)}
    assert len(lookup)==len(ids)
    return by_uid,lookup


def market_history(files,needed,val):
    # Independent inventory keyed by vector index, retaining timestamps, buyer, category, item ID and observed response.
    wanted=pl.Series(np.array(sorted(needed),np.int32));blocks=[]
    for path in files:
        q=pl.scan_parquet(path).select('timestamp','user_id','item_id','item_id__embedding_idx','category_id','target').filter(~pl.col('user_id').is_in(val.implode())).explode('item_id','item_id__embedding_idx','category_id','target').filter(pl.col('item_id__embedding_idx').is_in(wanted.implode())).collect()
        if len(q):blocks.append(q)
    table=pl.concat(blocks).sort('item_id__embedding_idx','timestamp');keys=table['item_id__embedding_idx'].to_numpy();off=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1,len(keys)]
    index={int(keys[a]):(a,b) for a,b in zip(off[:-1],off[1:])};arrays={k:table[k].to_numpy() for k in ('timestamp','user_id','item_id','category_id','target')}
    return index,arrays


def profile(original,d,row):
    assert np.array_equal(np.array(original['user_embedding'],dtype='i1'),d['user'][row]);ix=[];used=set()
    for j,it in enumerate(original[H[0]]):
        if it>0 and it not in used:used.add(it);ix.append(j)
    ix=ix[:32]
    for k,col in zip(['hist_idx','hcat','htype','hsource'],H[1:]):
        expect=np.r_[[original[col][j] for j in ix],[-1]*(32-len(ix))].astype(d[k].dtype)
        assert np.array_equal(d[k][row],expect)


def main(pilot=False,sample=440):
    work=WORK/'pilot128' if pilot else WORK;files=sorted(json.loads((EXISTING if pilot else WORK/'inventory.json').read_text()).values());pack=work/'train.npz'
    checksum=hashlib.sha256(pack.read_bytes()).hexdigest()
    with np.load(pack) as a:d=dict(a)
    assert all(k in d for k in ('future_id','now_id','donor_id','donor_uid','elapsed_events'))
    assert (d['donor_uid']!=d['uid']).all() and (d['donor_id']!=d['future_id']).all()
    val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('user_id').filter(pl.col('user_id')>0).unique().collect()['user_id']
    users,inv,cnt=np.unique(d['uid'],return_inverse=True,return_counts=True)
    assert not np.isin(users,val.to_numpy()).any() and not np.intersect1d(d['uid'][d['held']],d['uid'][~d['held']]).size
    assert len(np.unique(d['feed']))==len(users) and (cnt<=4).all() and np.allclose(np.bincount(inv,weights=d['weight']),1,atol=1e-7)
    assert np.all((d['ts']>=CUT)==d['held']) and np.all((d['next_ts']>=CUT)==d['held'])
    assert np.all(d['next_ts']>d['ts']) and np.all(d['next_ts']-d['ts']<=72*3600)
    n=len(d['uid']);assert all(v.shape[0]==n for v in d.values());rng=np.random.default_rng(314159)
    sel=[]
    for held in (True,False):
        pool=np.unique(d['uid'][d['held']==held]);sel.extend(rng.choice(pool,min(sample//2,len(pool)),replace=False))
    rows=np.flatnonzero(np.isin(d['uid'],sel));pairs,lookup=snapshots(files,d,rows);to_market=set();
    candidates=pl.scan_parquet(work/'potential.parquet').filter(pl.col('uid').is_in(pl.Series(np.asarray(sel,dtype='i4')).implode())).select('feed','future','observed_idx','elapsed_events').collect();potential_by_feed=defaultdict(list)
    for feed,it,v,elapsed in candidates.iter_rows():potential_by_feed[feed].append((it,v,elapsed));to_market.add(v)
    donor_events={};profiles={};metrics=Counter();extra=defaultdict(list);all_depths=defaultdict(list)
    # Check all earlier/later headers from raw, every event arm and exact negative listing in all sampled slates.
    ids_for_vector={}
    for i in rows:
        uid=int(d['uid'][i]);gap,ts,fi,li=pairs[uid];a,b=lookup[fi],lookup[li]
        assert a['user_id']==b['user_id']==uid and d['feed'][i]==fi and d['ts'][i]==a['timestamp']==ts and d['next_ts'][i]==b['timestamp']
        if fi not in profiles:
            profile(a,d,i);positive,seen,depth,align,overlap,common=anchored_events(a,b);profiles[fi]=(positive,seen,depth);metrics['full_overlap_exact']+=align;metrics['compared_history_events']+=overlap;extra['common_anchor'].append(common);extra['gap_hours'].append(gap/3600)
            first={}
            for j in range(depth-1,-1,-1):
                item=b[H[0]][j]
                if item>0 and item not in first:first[item]=(b[H[3]][j],b[H[4]][j])
            truth={}
            for item,label in zip(a['item_id'],a['target']):
                if item>0:truth[item]=max(label,truth.get(item,0))
            for item,label in truth.items():
                has=first.get(item)==(1,1);metrics['actually_shown_distinct']+=1;metrics['actual_positive']+=label;metrics['next_source1type1']+=has;metrics['intersection']+=int(has and label>0);metrics['any_new_event']+=int(item in first);metrics['any_and_actual']+=int(item in first and label>0)
        positive,seen,depth=profiles[fi];future=int(d['future_idx'][i]);now=int(d['now_idx'][i]);rand=int(d['shuffled_idx'][i]);cat=int(d['cat'][i]);neg=d['negative_idx'][i];neg=neg[neg>=0].astype(int);assert len(neg)>=2 and len(set(neg))==len(neg)
        items,ix,cc,pos,y=[np.asarray(a[k]) for k in S];past=set(a[H[0]]);future_evt=[z for z in positive if z[1]==future and z[2]==cat];assert len(future_evt)==1
        it,vi,c,dep=future_evt[0];assert d['future_id'][i]==it and d['elapsed_events'][i]==depth-1-dep;ids_for_vector[vi]=it;
        assert int(d['donor_id'][i]) not in set(a['item_id'])|set(a[H[0]])|set(b[H[0]])
        assert rand not in set(a[S[1]])|set(a[H[1]])|set(b[H[1]]);ids_for_vector[rand]=int(d['donor_id'][i]);
        du=int(d['donor_uid'][i]);_,dts,df,dl=pairs[du];assert (dts>=CUT)==d['held'][i] and dts//172800==ts//172800
        if du not in donor_events:donor_events[du]=anchored_events(lookup[df],lookup[dl])[0]
        assert any(it==d['donor_id'][i] and vx==rand and c==cat for it,vx,c,_ in donor_events[du]);metrics['donor_action_checked']+=1;
        all_depths[fi].append(dep);assert it not in items and it not in past
        assert not np.isin(it,np.asarray(a[H[0]])).any();assert np.any((ix==now)&(y==1)&(cc==cat));curr_ids=set(items[(ix==now)&(y==1)&(cc==cat)])
        assert len(curr_ids)==1 and d['now_id'][i] in curr_ids;ids_for_vector[now]=int(next(iter(curr_ids)));reach=pos[y>0].max();forbidden=set(items[y>0])|past|seen
        assert len({future,now,rand,*neg})==3+len(neg)
        for vi in neg:
            ok=(ix==vi)&(cc==cat)&(y==0)&(pos<=reach);assert ok.any();neg_ids=set(items[ok]);assert len(neg_ids)==1 and not (neg_ids&forbidden);ids_for_vector[int(vi)]=int(next(iter(neg_ids)))
        for tag,condition in [('shuffled_in_old_slate',rand in ix),('shuffled_in_old_history',rand in a[H[1]]),('shuffled_in_future_prefix',rand in b[H[1]][:depth]),('now_in_new_prefix',now in b[H[1]][:depth]),('now_in_future_known_source1type1',any(v==now and t==s==1 for v,t,s in zip(b[H[1]][:depth],b[H[3]][:depth],b[H[4]][:depth]))),('future_shown_on_later_slate',future in b['item_id__embedding_idx']),('future_in_actual_earlier_slate',future in ix)]:metrics[tag]+=int(condition)
        metrics['negative_rows_replayed']+=len(neg);to_market.update([future,now,rand,*map(int,neg)])
    for fi,deps in all_depths.items():metrics['kept_in_chronological_sequence']+=int(all(x>y for x,y in zip(deps,deps[1:])))
    market,cols=market_history(files,to_market,val)
    tau=cols['timestamp']; reactions=defaultdict(lambda:defaultdict(list));full_cat_disagree=0;available_cat_disagree=0
    for i in rows:
        ts=d['ts'][i];uid=d['uid'][i];cat=d['cat'][i];tagdata={};negative=d['negative_idx'][i];negative=negative[negative>=0]
        for arm,v in [('future',d['future_idx'][i]),('now',d['now_idx'][i]),('shuffled',d['shuffled_idx'][i])]+[('neg',v) for v in negative]:
            assert int(v) in market;a,b=market[int(v)];local=np.flatnonzero(tau[a:b]<ts)+a
            if arm in ('future','shuffled'):
                assert len(local)>0
                available_cat_disagree+=not np.any(cols['category_id'][local]==cat)
            if int(v) in ids_for_vector:assert np.all(cols['item_id'][a:b]==ids_for_vector[int(v)])
            full_cat_disagree+=not np.all(cols['category_id'][a:b]==cat)
            if arm in ('future','shuffled'):
                metrics[arm+'_prior_other_buyer']+=int(np.any(cols['user_id'][local]!=uid));metrics[arm+'_prior_positive']+=int(np.any(cols['target'][local]>0))
            local=local[cols['user_id'][local]!=uid];z=cols['target'][local];profile_values=[float(len(z)),float(z.sum()),float((z.sum()+.4)/(len(z)+20))]
            tagdata.setdefault(arm,[]).append(profile_values)
        for arm in ('future','now','shuffled','neg'):
            avg=np.array(tagdata[arm]).mean(0);reactions[arm]['impressions_positivecount_smoothedrate'].append(avg)
            if arm!='neg':
                rivals=np.asarray(tagdata['neg'])
                reactions[arm]['past_vs_actual_neg_win'].append([np.mean((avg[j]>rivals[:,j])+.5*(avg[j]==rivals[:,j])) for j in range(3)])
    # Independently verify truncation against all matched pre-market events, including omitted later events.
    for feed,deps in all_depths.items():
        a=lookup[feed];positive,_,length=profiles[feed];ts=a['timestamp'];valid={(it,v,length-1-depth) for it,v,cat,depth in positive};older=set(a[H[1]])|set(a[S[1]]);qual=[]
        for it,v,elapsed in potential_by_feed[feed]:
            assert (it,v,elapsed) in valid
            if v not in market or v in older:continue
            ma,mb=market[v]; mask=(tau[ma:mb]<ts)&(cols['item_id'][ma:mb]==it)
            if mask.any():qual.append(elapsed)
        first4=set(sorted(qual)[:4]);assert all(length-1-depth in first4 for depth in deps);metrics['first_four_verified_feeds']+=1
        metrics['more_than_four_available']+=int(len(qual)>4)
    result=dict(shards=len(files),dataset_sha256=checksum,pack_rows=n,pack_buyers=len(users),fit_buyers=len(np.unique(d['uid'][~d['held']])),held_buyers=len(np.unique(d['uid'][d['held']])),max_rows_per_buyer=int(cnt.max()),weight_max_error=float(abs(np.bincount(inv,weights=d['weight'])-1).max()),known_val_overlap=0,replayed_buyers=len(sel),replayed_donor_buyers=len(donor_events),replayed_rows=len(rows),market_vector_ids=len(to_market),market_any_historical_category_disagreement=full_cat_disagree,available_in_train_but_never_in_future_category_before=available_cat_disagree,common_anchor_q10_q50_q90=np.quantile(extra['common_anchor'],[.1,.5,.9]).tolist(),gap_hours_q10_q50_q90=np.quantile(extra['gap_hours'],[.1,.5,.9]).tolist(),counts=dict(metrics),past_market_by_arm={})
    # Equal buyer weight including for the stratified audit sample.
    weight=d['weight'][rows];
    for arm,vals in reactions.items():result['past_market_by_arm'][arm]={k:np.average(v,weights=weight,axis=0).tolist() for k,v in vals.items()}
    assert checksum==hashlib.sha256(pack.read_bytes()).hexdigest()
    result['next_source1type1_on_logged_candidates']={'precision':metrics['intersection']/metrics['next_source1type1'],'recall':metrics['intersection']/metrics['actual_positive'],'any_event_precision':metrics['any_and_actual']/metrics['any_new_event'],'any_event_recall':metrics['any_and_actual']/metrics['actual_positive']}
    (HERE/('audit-'+str(len(files))+'.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--pilot128',action='store_true');cli.add_argument('--sample-buyers',type=int,default=440);a=cli.parse_args();main(a.pilot128,a.sample_buyers)
