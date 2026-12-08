"""Complete chronological state targets and complete anchor slates from all 512 train shards."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

import numpy as np
import polars as pl

from ..prospective_choices.data import roster
from ..organic_choices.data import CUT,H
from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-forecast-state-full')
INVENTORY=Path('/tmp/avito-prospective-choices/inventory.json')
WIDTH=256
FLOATS=[f'f{i}' for i in range(1,6)]
CAND=['item_id','item_id__embedding_idx','category_id','target',*FLOATS]
INPUT=['feed_id','timestamp','user_id','user_embedding',*H,*CAND]
SEED=461125
# Source primary eligibility depends only on nonzero state endpoints and calendar continuity.
# Keep exact unchanged states; a subset uses a prespecified 24 h gap, independent of target angle.
STABLE_SECONDS=86400


def digest(path):
    with open(path,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def source_roster():
    files=list(json.loads(INVENTORY.read_text()).values())
    assert len(files)==512
    pairs,official=roster(files)
    assert len(pairs)==pairs['user_id'].n_unique()==pairs['feed_id'].n_unique()
    assert not pairs['user_id'].is_in(official.implode()).any()
    assert ((pairs['timestamp']<CUT)==(pairs['next_timestamp']<CUT)).all()
    assert pairs['gap'].min()>0 and pairs['gap'].max()<=72*3600
    return files,pairs.sort('feed_id')


def stage():
    WORK.mkdir(exist_ok=True)
    files,pairs=source_roster()
    pairs.write_parquet(WORK/'roster.parquet')
    older=pairs['feed_id'].implode(); later=pairs['next_feed_id'].implode()
    for f,name,ids,cols in [(files,'anchors',older,[*INPUT,'pos']),
            (files,'endpoints',later,['feed_id','user_id','timestamp','user_embedding'])]:
        dest=WORK/(name+'.parquet')
        temp=dest.with_suffix('.partial')
        pl.scan_parquet(f).select(cols).filter(pl.col('feed_id').is_in(ids)).sink_parquet(temp,compression='zstd',engine='streaming')
        temp.replace(dest)
    print('staged',len(pairs),'strict chronological pairs',flush=True)


def save_pack(path,pack):
    temp=path.with_suffix('.partial')
    with ZipFile(temp,'w',compression=ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
        for key,arr in pack.items():
            with archive.open(key+'.npy','w',force_zip64=True) as member:
                np.lib.format.write_array(member,np.ascontiguousarray(arr),allow_pickle=False)
    temp.replace(path)


def unit_cos(a,b):
    denom=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return (a*b).sum(axis=-1)/np.where(denom>0,denom,1.)


def valid_lookup(index,exists):
    assert index.min(initial=-1)>=-1 and index.max(initial=-1)<len(exists)
    return (index>=0)&exists[index.clip(0)]


def states(frame):
    return frame['user_embedding'].explode().to_numpy().reshape(len(frame),128).astype('i1',copy=False)


def hash_keys(owner,items):
    return (owner.astype('u8')<<np.uint64(32))|items.astype('u4').astype('u8')


def flags(candidate_item,candidate_owner,hitem,howner):
    candkey=hash_keys(candidate_owner,candidate_item)
    hkey=hash_keys(howner,hitem)
    _,inverse,counts=np.unique(candkey,return_inverse=True,return_counts=True)
    repeated=np.zeros(len(hitem),bool)
    _,first=np.unique(hkey,return_index=True); repeated[hitem>0]=True;repeated[first]=False
    return (counts[inverse]>1)&(candidate_item>0),np.isin(candkey,hkey)&(candidate_item>0),repeated


def sample_pairs(d,frame_offset,start,end,table):
    # Return global flat offsets in the original published candidate ordering.
    m=d['offset']; ix0=m[start];ix1=m[end]; n=np.diff(m[start:end+1])
    row=np.repeat(np.arange(end-start,dtype='i4'),n)
    old=d['user'][start:end].astype('f4')
    old/=np.maximum(np.linalg.norm(old,axis=1,keepdims=True),1e-6)
    ix=d['cand_idx'][ix0:ix1]
    cos=np.zeros(len(ix),'f4')
    for a in range(0,len(ix),16384):
        b=min(a+16384,len(ix));vv=table[ix[a:b].clip(0)].astype('f4')
        norms=np.sqrt(np.einsum('ij,ij->i',vv,vv)).clip(1e-6)
        cos[a:b]=np.einsum('ij,ij->i',vv,old[row[a:b]])/norms
    for fi in range(start,end):
        if not d['state_valid'][fi]:continue
        off=m[fi]; stop=m[fi+1]; sl=slice(off,stop)
        y=d['target'][sl]; cat=d['cat'][sl]; slot=d['slot'][sl].astype('i4');item=d['item'][sl]
        valid=d['cand_has_vec'][sl]&~d['cand_dup'][sl]&~d['cand_seen'][sl]&(item>0)&(cat>0)
        pos=np.flatnonzero(valid&(y>0))
        if not len(pos):continue
        deepest=slot[y>0].max()
        neg=np.flatnonzero(valid&(y==0)&(slot<=deepest))
        if not len(neg):continue
        cats=np.bincount(cat[neg].astype(int),minlength=128)
        pos=pos[cats[cat[pos]]>0]
        if not len(pos):continue
        # A deterministic uniform-looking choice among eligible positives. No future vector or current numeric feature.
        feed=int(d['feed'][fi])
        rng_seed=((feed^SEED)*0x9e3779b97f4a7c15)&((1<<64)-1)
        p=pos[(rng_seed^(rng_seed>>32))%len(pos)]
        neg=neg[cat[neg]==cat[p]]
        distance=np.abs(slot[neg]-slot[p])
        near=neg[np.lexsort((item[neg],distance))[0]]
        off0=off-ix0
        cosgap=np.abs(cos[off0+neg]-cos[off0+p])
        cost=cosgap+.05*np.minimum(distance,32)/32
        hard=neg[np.lexsort((item[neg],distance,cost))[0]]
        d['pair_pos'][fi]=off+p;d['pair_neg'][fi]=off+near;d['pair_hard'][fi]=off+hard


def fields(split):
    source=split=='train'
    table=embeddings(RAW_TRAIN if source else RAW_VAL)
    exists=np.zeros(len(table),bool)
    for off in range(0,len(table),200000):
        exists[off:off+200000]=table[off:off+200000].any(axis=1)
    if source:
        f=pl.read_parquet(WORK/'anchors.parquet').sort('feed_id')
        p=pl.read_parquet(WORK/'roster.parquet').sort('feed_id')
        final=(p.select('next_feed_id').join(pl.read_parquet(WORK/'endpoints.parquet').rename({'feed_id':'next_feed_id'}),
                                   on='next_feed_id',validate='1:1',maintain_order='left'))
        assert f['feed_id'].equals(p['feed_id']) and f['timestamp'].equals(p['timestamp']) and f['user_id'].equals(p['user_id'])
        assert final['user_id'].equals(p['user_id']) and final['timestamp'].equals(p['next_timestamp'])
    else:
        f=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=INPUT).sort('feed_id')
    n=len(f)
    length=f['item_id'].list.len().to_numpy()
    assert length.min()>0
    off=np.r_[np.int64(0),np.cumsum(length,dtype=np.int64)];size=int(off[-1])
    d={'feed':f['feed_id'].to_numpy(),'uid':f['user_id'].to_numpy(),'ts':f['timestamp'].to_numpy(),
       'user':states(f),'offset':off}
    if source:
        d.update(next_feed=p['next_feed_id'].to_numpy(),next_ts=p['next_timestamp'].to_numpy(),next_user=states(final),
                 held=p['timestamp'].to_numpy()>=CUT)
        d['state_valid']=d['user'].any(axis=1)&d['next_user'].any(axis=1)
        d['stable']=d['state_valid']&((d['next_ts']-d['ts'])<=STABLE_SECONDS)
        for k in ['pair_pos','pair_neg','pair_hard']:d[k]=np.full(n,-1,'i4')
    for old,new,dt in [('item_id','item','i4'),('item_id__embedding_idx','cand_idx','i4'),('category_id','cat','i1'),('target','target','i1')]:
        d[new]=f[old].explode().to_numpy().astype(dt,copy=False);assert len(d[new])==size
    d['slot']=f['pos'].explode().to_numpy().astype('i2',copy=False) if source else np.full(size,-1,'i2')
    d['raw']=np.column_stack([f[k].explode().to_numpy() for k in FLOATS]).astype('f4',copy=False)
    assert np.isfinite(d['raw']).all()
    d['cand_has_vec']=valid_lookup(d['cand_idx'],exists)
    d['cand_dup']=np.zeros(size,bool); d['cand_seen']=np.zeros(size,bool)
    hn=f[H[0]].list.len().to_numpy().astype('i2');assert hn.min()>=0 and hn.max()<=WIDTH
    d['hist_n']=hn
    for k,dt in zip(('hist_item','hist_idx','hcat','htype','hsource'),('i4','i4','i1','i1','i1'),strict=True):
        d[k]=np.full((n,WIDTH),-1,dt)
    d['hist_mask']=np.arange(WIDTH)[None,:]<hn[:,None]
    d['hist_has_vec']=np.zeros((n,WIDTH),bool);d['hist_repeat']=np.zeros((n,WIDTH),bool)
    for l in range(0,n,1024):
        r=min(l+1024,n);df=f.slice(l,r-l)
        hlen=hn[l:r];g=np.repeat(np.arange(r-l,dtype='i4'),hlen)
        rank=np.arange(len(g),dtype='i4')-np.repeat(np.r_[0,np.cumsum(hlen.astype('i4'))[:-1]],hlen)
        arrays={}
        for k,key in zip(H,('hist_item','hist_idx','hcat','htype','hsource'),strict=True):
            a=df[k].list.explode(keep_nulls=False,empty_as_null=False).to_numpy()
            assert len(a)==len(g)
            arrays[key]=a;d[key][l+g,rank]=a
        d['hist_has_vec'][l+g,rank]=valid_lookup(arrays['hist_idx'],exists)
        c=np.repeat(np.arange(r-l,dtype='i4'),length[l:r])
        ix=slice(off[l],off[r]); dup,seen,hr=flags(d['item'][ix],c,arrays['hist_item'],g)
        d['cand_dup'][ix]=dup;d['cand_seen'][ix]=seen;d['hist_repeat'][l+g,rank]=hr
        if source:sample_pairs(d,off,l,r,table)
        if l and l%32768==0:print(split,'packed',l,'of',n,flush=True)
    assert np.array_equal(d['hist_mask'].sum(1),d['hist_n'])
    return d


def quant(x):
    return np.quantile(x,[0,.05,.5,.95,1]).tolist() if len(x) else None


def summarize(split,d):
    n=len(d['feed']);total=int(d['offset'][-1])
    report={'feeds':n,'candidates':total,'distinct_known_users':int(len(np.unique(d['uid'][d['uid']>0]))),
            'zero_users':int((~d['user'].any(axis=1)).sum()),'max_history':int(d['hist_n'].max()),
            'history_events':int(d['hist_mask'].sum()),'history_events_missing_vector':int((d['hist_mask']&~d['hist_has_vec']).sum()),
            'history_repeat_event_rows':int(d['hist_repeat'].sum()),'length_256_history':int((d['hist_n']==256).sum()),
            'candidate_rows_missing_vector':int((~d['cand_has_vec']).sum()),'candidate_duplicate_id_rows':int(d['cand_dup'].sum()),
            'candidate_rows_seen_in_prior_history':int(d['cand_seen'].sum()),'candidate_unknown_id_rows':int((d['item']<=0).sum())}
    if split=='val':return report
    c=unit_cos(d['user'].astype('f4'),d['next_user'].astype('f4')).clip(-1.,1.)
    same=np.all(d['user']==d['next_user'],axis=1)
    report['splits']={}
    for tag,use in [('train',~d['held']),('held',d['held'])]:
        mask=d['state_valid']&use
        covered=use&(d['pair_pos']>=0)
        a=d['pair_pos'][covered];b=d['pair_neg'][covered];h=d['pair_hard'][covered]
        assert (d['target'][a]==1).all() and (d['target'][b]==0).all() and (d['target'][h]==0).all()
        assert (d['cat'][a]==d['cat'][b]).all() and (d['cat'][a]==d['cat'][h]).all()
        assert not d['cand_dup'][np.r_[a,b,h]].any() and not d['cand_seen'][np.r_[a,b,h]].any()
        report['splits'][tag]={'feeds':int(use.sum()),'available_state_pairs':int(mask.sum()),'zero_anchor':int((use&~d['user'].any(axis=1)).sum()),
            'zero_next':int((use&~d['next_user'].any(axis=1)).sum()),'exact_vectors_equal_nonzero':int((mask&same).sum()),
            'stable_24h_available':int((use&d['stable']).sum()),'gap_hours_min_p05_median_p95_max':quant((d['next_ts'][use]-d['ts'][use])/3600),
            'angle_degrees_min_p05_median_p95_max':quant(np.rad2deg(np.arccos(c[mask].astype('f8')))),
            'cosine_min_p05_median_p95_max':quant(c[mask]),'eligible_original_choice_pairs':int(covered.sum()),
            'near_and_hard_identical':int((b==h).sum()),'near_position_gap_median':float(np.median(np.abs(d['slot'][a]-d['slot'][b]))),
            'hard_position_gap_median':float(np.median(np.abs(d['slot'][a]-d['slot'][h])))}
    return report


def build(split):
    print('construct',split,flush=True)
    d=fields(split)
    stats=summarize(split,d)
    out=WORK/(split+'.npz');save_pack(out,d)
    stats['sha256']=digest(out)
    report_path=WORK/(split+'-stats.json')
    report_path.write_text(json.dumps(stats,indent=2)+'\n')
    print(split,'ready',stats,flush=True)


def replay(split,rng):
    from collections import Counter
    source=split=='train'
    fields=['feed','uid','ts','user','item','cand_idx','cat','target','slot','raw','offset','hist_item','hist_idx','hcat','htype','hsource',
            'hist_n','hist_mask','hist_has_vec','hist_repeat','cand_dup','cand_seen','cand_has_vec']
    if source:fields+=['next_feed','next_ts','next_user','pair_pos','pair_neg','pair_hard','held','state_valid','stable']
    with np.load(WORK/(split+'.npz'),allow_pickle=False) as z:d={k:z[k] for k in fields}
    table=embeddings(RAW_TRAIN if source else RAW_VAL)
    files=list(json.loads(INVENTORY.read_text()).values())
    if source:
        ss=[]
        for flag in (False,True):
            for valid in (False,True):
                sel=np.flatnonzero((d['held']==flag)&((d['pair_pos']>=0)==valid))
                if len(sel):ss.extend(rng.choice(sel,min(len(sel),8),replace=False).tolist())
        ids=np.unique(ss)
        users=pl.Series(d['uid'][ids]).implode()
        src=(pl.scan_parquet(files).select(*INPUT,'pos').filter(pl.col('user_id').is_in(users))
              .collect().sort('user_id','timestamp','feed_id'))
        targets={r['feed_id']:r for r in src.iter_rows(named=True)}
        by_uid={}
        for r in src.iter_rows(named=True):by_uid.setdefault(r['user_id'],[]).append(r)
        official=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('user_id').unique().collect()
        assert len(d['uid'])==len(np.unique(d['uid'])) and not np.isin(d['uid'],official['user_id'].to_numpy()).any()
        assert not np.intersect1d(d['uid'][d['held']],d['uid'][~d['held']]).size
        assert np.all(((d['ts']>=CUT)==(d['next_ts']>=CUT))&(d['next_ts']>d['ts'])&(d['next_ts']-d['ts']<=72*3600))
    else:
        ids=rng.choice(len(d['feed']),24,replace=False)
        src=(pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select(INPUT).filter(pl.col('feed_id').is_in(pl.Series(d['feed'][ids]).implode())).collect())
        targets={r['feed_id']:r for r in src.iter_rows(named=True)}
    nc=nh=paired=0;hard_roundoff=0.
    for i in ids:
        row=targets[int(d['feed'][i])]
        np.testing.assert_array_equal(d['user'][i],row['user_embedding'])
        assert d['ts'][i]==row['timestamp'] and d['uid'][i]==row['user_id']
        if source:
            records=by_uid[row['user_id']]
            nt=Counter(r['timestamp'] for r in records)
            options=[(b['timestamp']-a['timestamp'],a['timestamp'],a['feed_id'],b['feed_id']) for a,b in zip(records[:-1],records[1:]) if
                     0<b['timestamp']-a['timestamp']<=72*3600 and nt[a['timestamp']]==nt[b['timestamp']]==1 and (a['timestamp']>=CUT)==(b['timestamp']>=CUT)]
            _,_,begin,end=min(options)
            assert begin==row['feed_id'] and d['next_feed'][i]==end and d['next_ts'][i]==targets[end]['timestamp']
            np.testing.assert_array_equal(d['next_user'][i],targets[end]['user_embedding'])
            good=bool(any(row['user_embedding']) and any(targets[end]['user_embedding']))
            assert d['state_valid'][i]==good and d['stable'][i]==(good and (targets[end]['timestamp']-row['timestamp']<=STABLE_SECONDS))
        n=len(row['item_id']); nhist=len(row[H[0]]);nc+=n;nh+=nhist
        lo=int(d['offset'][i]);hi=int(d['offset'][i+1]);sl=slice(lo,hi);assert hi-lo==n
        for key,raw in [('item','item_id'),('cand_idx','item_id__embedding_idx'),('cat','category_id'),('target','target')]:
            np.testing.assert_array_equal(d[key][sl],row[raw])
        np.testing.assert_array_equal(d['raw'][sl],np.stack([row[k] for k in FLOATS],axis=1))
        np.testing.assert_array_equal(d['slot'][sl],row['pos'] if source else np.full(n,-1))
        assert nhist==d['hist_n'][i]; np.testing.assert_array_equal(d['hist_mask'][i],np.arange(WIDTH)<nhist)
        for key,raw in zip(['hist_item','hist_idx','hcat','htype','hsource'],H,strict=True):
            np.testing.assert_array_equal(d[key][i,:nhist],row[raw]); assert np.all(d[key][i,nhist:]==-1)
        past=set(); dups=Counter(row['item_id'])
        for j,item in enumerate(row[H[0]]):
            assert d['hist_repeat'][i,j]==(item>0 and item in past)
            index=row[H[1]][j]
            assert d['hist_has_vec'][i,j]==(index>=0 and table[index].any())
            past.add(item)
        for j,(item,idx) in enumerate(zip(row['item_id'],row['item_id__embedding_idx'],strict=True)):
            assert d['cand_dup'][lo+j]==(item>0 and dups[item]>1)
            assert d['cand_seen'][lo+j]==(item>0 and item in past)
            assert d['cand_has_vec'][lo+j]==(idx>=0 and table[idx].any())
        if not source:continue
        usable=[j for j,item in enumerate(row['item_id']) if good and item>0 and item not in past and dups[item]==1 and
                   row['category_id'][j]>0 and row['item_id__embedding_idx'][j]>=0 and table[row['item_id__embedding_idx'][j]].any()]
        last=max((pos for pos,y in zip(row['pos'],row['target']) if y),default=-1)
        neg=[j for j in usable if row['target'][j]==0 and row['pos'][j]<=last]
        pos=[j for j in usable if row['target'][j] and any(row['category_id'][k]==row['category_id'][j] for k in neg)]
        if not pos:
            assert all(d[k][i]==-1 for k in ('pair_pos','pair_neg','pair_hard'));continue
        seed=((row['feed_id']^SEED)*0x9e3779b97f4a7c15)&((1<<64)-1)
        chosen=pos[(seed^(seed>>32))%len(pos)]
        assert d['pair_pos'][i]==lo+chosen
        candidates=[k for k in neg if row['category_id'][k]==row['category_id'][chosen]]
        def distance(k):return abs(row['pos'][chosen]-row['pos'][k])
        nearest=min(candidates,key=lambda k:(distance(k),row['item_id'][k]))
        assert d['pair_neg'][i]==lo+nearest
        u=np.array(row['user_embedding'],dtype='f8');u/=np.linalg.norm(u)
        def cos(k):
            v=np.asarray(table[row['item_id__embedding_idx'][k]],dtype='f8')
            return float((v@u)/np.linalg.norm(v))
        pc=cos(chosen)
        def cost(k):return abs(cos(k)-pc)+.05*min(distance(k),32)/32
        hard=min(candidates,key=lambda k:(cost(k),distance(k),row['item_id'][k]))
        stored=int(d['pair_hard'][i])-lo
        assert stored in candidates
        if hard!=stored:
            error=abs(cost(hard)-cost(stored));hard_roundoff=max(hard_roundoff,error);assert error<1e-6
        paired+=1
    return {'raw_feeds_checked':len(ids),'all_candidate_rows_checked':nc,'all_history_events_checked':nh,
            'paired_examples_checked':paired,'max_float64_hard_cost_discrepancy':hard_roundoff}


def direction_oracle():
    """Read true next states exclusively on held source buyers and compare against their observed anchor choices."""
    with np.load(WORK/'train.npz') as z:
        k=['held','state_valid','pair_pos','pair_neg','pair_hard','ts','next_ts','cand_idx','slot','user','next_user']
        d={key:z[key] for key in k}
    use=np.flatnonzero(d['held']&d['state_valid']&(d['pair_pos']>=0))
    def units(value):
        x=np.asarray(value,dtype='f8')
        return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-15)
    u=units(d['user'][use]); v=units(d['next_user'][use]); dot=np.einsum('ij,ij->i',u,v).clip(-1,1)
    change=v-dot[:,None]*u
    norm=np.linalg.norm(change,axis=1)
    active=norm>=1e-9
    tangent=np.zeros_like(change);tangent[active]=change[active]/norm[active,None]
    age=(d['next_ts'][use]-d['ts'][use])/3600
    indexes=d['cand_idx'];slots=d['slot'];vec=embeddings(RAW_TRAIN)
    out={}
    for key in ['pair_neg','pair_hard']:
        positive=d['pair_pos'][use];negative=d[key][use]
        dx=units(vec[indexes[positive]])-units(vec[indexes[negative]])
        gap=np.abs(slots[positive].astype(int)-slots[negative])
        old=np.einsum('ij,ij->i',u,dx); future=np.einsum('ij,ij->i',v,dx)
        direction=np.einsum('ij,ij->i',tangent,dx)
        match=(np.abs(old)<=.05)&(gap<=12)
        counts={}
        for name,sel in [('all',np.ones(len(use),bool)),('le_24h',age<=24),('le_1h',age<=1),
                   ('matched_oldcos05_pos12',match),('le_24h_matched_oldcos05_pos12',(age<=24)&match),
                   ('le_1h_matched_oldcos05_pos12',(age<=1)&match)]:
            valid=sel&active
            z={'total_rows_with_both_states':int(sel.sum()),'unchanged_direction':int((sel&~active).sum()),'evaluated':int(valid.sum())}
            for tag,score in [('original_user',old),('actual_next_user',future),('actual_unit_tangent',direction)]:
                arr=score[valid]
                win=arr>1e-12;tie=np.abs(arr)<=1e-12
                start=old[valid];z[tag]={'correct':int(win.sum()),'ties':int(tie.sum()),'accuracy_half_for_tie':float(np.mean(win+.5*tie)),
                    'fixed_vs_original':int((win&(start< -1e-12)).sum()),'harmed_vs_original':int(((arr< -1e-12)&(start>1e-12)).sum())}
            counts[name]=z
        out[key]=counts
    return {'uses_future_source_for_diagnostic_only':True,'angular_change_min_sine':1e-9,'score_tie_epsilon':1e-12,
       'explanation':'Each score is a dot product of the unit state or unit tangent with the difference of the unit positive and unit negative listing vectors. Identical/degenerate directions excluded consistently from all three comparisons.', 'source_held':out}


def invariance():
    """Exercise the actual runtime input builder before and after replacing non-anchor information."""
    import tempfile
    import torch
    from .model import StateForecaster
    from .run import packed,get,common_predict
    rng=np.random.default_rng(461129);device=torch.device('cpu');torch.set_num_threads(2)
    with np.load(WORK/'train.npz') as z:
        n=len(z['feed']);off=z['offset']; rows=np.sort(rng.choice(n,12,replace=False))
        ix=np.concatenate([np.arange(off[j],off[j+1]) for j in rows])
        base={}
        for key in z.files:
            a=z[key]
            if key=='offset':base[key]=np.r_[0,np.cumsum(np.diff(off)[rows])]
            else:base[key]=a[rows] if len(a)==n else a[ix]
    shuffled={k:v.copy() for k,v in base.items()}
    for key in ('next_user','next_ts','next_feed','uid'):shuffled[key]=shuffled[key][::-1].copy()
    shuffled['target']=1-shuffled['target'];shuffled['slot']=shuffled['slot'][::-1].copy()
    for key in ('state_valid','held','stable'):shuffled[key]=~shuffled[key]
    for key in ('pair_pos','pair_neg','pair_hard'):shuffled[key][:]=-1
    assert np.any(base['next_user']!=shuffled['next_user']) and np.any(base['target']!=shuffled['target'])
    result=[];all_contexts=[]
    torch.manual_seed(461130);model=StateForecaster().eval()
    coefs=rng.normal(0,.1,size=(128*3+5,128)).astype('f4')
    with tempfile.TemporaryDirectory(dir=WORK) as tmp,torch.inference_mode():
        for tag,data in [('original',base),('substituted',shuffled)]:
            path=Path(tmp)/(tag+'.npz');np.savez(path,**data)
            d,b,u,c=packed(path,RAW_TRAIN,device)
            ctx,available=get(np.arange(len(rows)),d,b,device)
            # Full-slate and history-only execution, using a common component fixed across both passes.
            prior=torch.from_numpy(common_predict(u,c,coefs))
            states=[model(*ctx,history_only,prior).numpy() for history_only in (False,True)]
            result.append(states);all_contexts.append([t.numpy() for t in ctx]+[available])
    for left,right in zip(*all_contexts,strict=True):np.testing.assert_array_equal(left,right)
    diff=max(float(np.abs(x-y).max()) for x,y in zip(*result,strict=True));assert diff==0.
    report_file=HERE/'source-audit.json';report=json.loads(report_file.read_text())
    hist={}
    for split in ('train','val'):
        with np.load(WORK/(split+'.npz')) as f:
            m=f['hist_mask'];counts=f['hist_n']; size=int(m.sum())
            assert np.array_equal(m.sum(axis=1),counts)
            assert np.array_equal(m,np.arange(WIDTH)[None,:]<counts[:,None])
            hist[split]={'all_feed_masks_checked':len(counts),'true_events':size,'sum_original_lengths':int(counts.sum())}
    report['runtime_information_boundary']={'runtime_input_builder':'packed + get + StateForecaster.forward',
       'sample_anchor_feeds':len(rows),'candidate_rows':len(ix),'unchanged_runtime_context_arrays':len(all_contexts[0]),
       'substituted_fields':['next_user','next_ts','next_feed','uid','state_valid','held','stable','target','slot','pair_pos','pair_neg','pair_hard'],
       'max_absolute_output_change_full_and_history_only':diff,'complete_temporal_mask_check':hist}
    temp=report_file.with_suffix('.partial');temp.write_text(json.dumps(report,indent=2)+'\n');temp.replace(report_file)
    print(report['runtime_information_boundary'],flush=True)

def audit():
    rng=np.random.default_rng(461126)
    report={'roster_rule':'Consecutive strictly ordered unique timestamp endpoints within 72 hours on the same side of CUT, smallest time gap then earliest anchor per known buyer, before observing embeddings; official known validation buyers excluded.',
       'source_shards':512,'split_cutoff':CUT,'state_valid':'Both signed 128D vectors have nonzero norm. Identical states remain in training.',
       'stable_diagnostic':'Both nonzero, horizon <= 24 hours, independent of the next direction.',
       'history':'All raw events in published newest-first order; hist_mask includes events with missing vectors; hist_repeat is true only after the first occurrence of a known ID.',
       'candidate_flags':'Every original row is preserved. cand_dup marks all occurrences of a repeated known ID in the same slate. cand_seen uses exact item IDs in anchor history. A vector is available only for a nonnegative table index with nonzero norm.',
       'pair_rule':'Deterministic positive among unique positive items with an eligible same-category negative, both vector-covered and absent from history. Negative no deeper than deepest observed positive. Near minimizes slot gap; hard minimizes old-user cosine gap + 0.05 * min(slot gap,32)/32. Ties by gap then item. Both diagnostics may select the same negative.',
       'data':{s:json.loads((WORK/(s+'-stats.json')).read_text()) for s in ('train','val')},
       'independent_raw_replay':{s:replay(s,rng) for s in ('train','val')},
       'held_direction_oracle':direction_oracle()}
    temp=HERE/'source-audit.partial';temp.write_text(json.dumps(report,indent=2)+'\n');temp.replace(HERE/'source-audit.json')
    print('Independent full candidate and sequence replay',report['independent_raw_replay'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('part',choices=['all','stage','train','val','audit','invariance'],default='all',nargs='?')
    args=parser.parse_args()
    if args.part in ('all','stage'):stage()
    for split in ('train','val'):
        if args.part in ('all',split):build(split)
    if args.part in ('all','audit'):audit()
    if args.part=='invariance':invariance()
