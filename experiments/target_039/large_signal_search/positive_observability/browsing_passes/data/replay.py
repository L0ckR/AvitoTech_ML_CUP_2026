"""Independent raw-parquet reconstruction of sequence order, the constrained shuffle, and brackets."""
from collections import Counter,defaultdict
import numpy as np
import polars as pl
from ...data.stage import HIST,WORK as ORIGIN
from ...data.raw_replay import alignment
from ....sequential_transducer.data import ROOT
from ....sequential_transducer.stage import inventory
from .pairs import WORK,NAMES,name,write


def mix(k):
    mask=(1<<64)-1
    k=(k+0x9e3779b97f4a7c15)&mask;k=((k^(k>>30))*0xbf58476d1ce4e5b9)&mask
    k=((k^(k>>27))*0x94d049bb133111eb)&mask
    return k^(k>>31)


def main():
    rng=np.random.default_rng(891253)
    sam=[];ids=set();files=set()
    for arm in NAMES:
        p=dict(np.load(name(arm,'pairs')))
        for l,r in [(0,0),(0,1),(1,0),(1,1)]:
            q=(p['left_target']==l)&(p['right_target']==r)
            for cut in (3600,86400):
                choices=np.flatnonzero(q&(p['gap']<=cut))
                for n in rng.choice(choices,2,replace=False):sam.append((arm,'pair',{k:v[n] for k,v in p.items()}))
        a=dict(np.load(name(arm,'passes')));cnt=np.diff(a['offset'])
        picks=np.flatnonzero((cnt>=2)&a['raw_adjacent'])
        for n in rng.choice(picks,10,replace=False):
            v={k:a[k][n] for k in p};lo,hi=a['offset'][n:n+2]
            for k in ('rows','recovery','future_slot','outside_slot','outside_recovery','mirror_error'):v[k]=a[k][lo:hi]
            sam.append((arm,'pass',v))
    for _,_,v in sam:
        p=v['part'];g=v['menu'];ctx=np.load(ORIGIN/'anchor16'/f'{p:03d}'/'context.npy',mmap_mode='r')[g]
        fid=int(np.load(ROOT/'train'/f'{ctx[0]:03d}'/'feed.npy',mmap_mode='r')[ctx[1]])
        v['_next']=fid;ids.update([int(v['feed']),fid]);files.update([int(p),int(ctx[0])])
    paths=inventory('train');fields=['feed_id','user_id','timestamp','item_id','category_id','target','pos',*HIST]
    raw=(pl.scan_parquet([str(paths[k]) for k in files]).select(fields)
         .filter(pl.col('feed_id').is_in(pl.Series(list(ids),dtype=pl.Int32).implode())).collect())
    table={v['feed_id']:v for v in raw.iter_rows(named=True)}
    inside=outside=adjacent=0
    for arm,example,v in sam:
        a,b=table[int(v['feed'])],table[v['_next']]
        assert a['user_id']==b['user_id']==v['uid'] and b['timestamp']-a['timestamp']==v['gap']
        old,new=(list(zip(*(r[k] for k in HIST))) for r in (a,b));code,add,shared=alignment(old,new,True);assert code==1
        recent=new[:add];tail=new[add+shared:];old_ids={w[0] for w in old};late_ids={w[0] for w in tail}
        ids0=Counter(a['item_id']);freq=Counter(w[0] for w in recent)
        status=[];event=[];groups=defaultdict(list)
        for k,(it,cat,y) in enumerate(zip(a['item_id'],a['category_id'],a['target'])):
            j=next((s for s,w in enumerate(recent) if w[0]==it),-1)
            ambiguous=(it<=0 or ids0[it]!=1 or it in old_ids or it in late_ids or freq[it]>1 or (j>=0 and recent[j][1]!=cat))
            state=2 if ambiguous else int(j>=0)
            status.append(state);event.append(j if state==1 else -1)
            if state==1:
                key=(cat,recent[j][2],recent[j][3],y) if arm=='conditional_sham' else ()
                groups[key].append(k)
        assigned={}
        for key,group in groups.items():
            if arm=='real':assigned.update((k,event[k]) for k in group);continue
            ordered=sorted(group,key=lambda k:mix((int(a['feed_id'])<<32)+a['item_id'][k]+501137))
            assigned.update(zip(ordered,sorted(event[k] for k in group)))
        ix=sorted(assigned,key=assigned.get,reverse=True)
        L,R=int(v['left_slot']),int(v['right_slot'])
        assert ix[ix.index(L)+1]==R
        for key,k in [('left',L),('right',R)]:
            assert v[key+'_item']==a['item_id'][k] and v[key+'_position']==a['pos'][k] and v[key+'_target']==a['target'][k]
            assert v[key+'_actual_event_slot']==event[k] and assigned[k]==v[key+'_event_slot']
            assert new[event[k]]==(a['item_id'][k],v[key+'_cat'],v[key+'_type'],v[key+'_source'])
        adjacent+=int(assigned[L]-assigned[R]==1)
        if example=='pass':
            l,r=a['pos'][L],a['pos'][R];assert l<r and a['target'][L]==a['target'][R]==1
            slots=[j for j,z in enumerate(a['target']) if z==0 and l<a['pos'][j]<r]
            np.testing.assert_array_equal(slots,v['rows']);np.testing.assert_array_equal(np.array(status)[slots],v['recovery'])
            np.testing.assert_array_equal(np.array(event)[slots],v['future_slot']);inside+=len(slots)
            for s,ext,st,err in zip(slots,v['outside_slot'],v['outside_recovery'],v['mirror_error']):
                a0=a['pos'][s];mirror=2*l-a0 if a0-l<=r-a0 else 2*r-a0
                choices=[j for j,y in enumerate(a['target']) if y==0 and a['category_id'][j]==a['category_id'][s] and (a['pos'][j]<l or a['pos'][j]>r) and
                         abs(a['pos'][j]-mirror)<=2 and a['item_id'][j]!=a['item_id'][s]]
                expect=min(choices,key=lambda j:(abs(a['pos'][j]-mirror),a['item_id'][j])) if choices else -1
                assert ext==expect
                if ext>=0:assert st==status[ext] and err==abs(a['pos'][ext]-mirror);outside+=1
    out=dict(pair_or_bracket_checks=len(sam),raw_source_shards=len(files),source_raw_snapshots=len(raw),examples_adjacent_in_assigned_history=adjacent,
             independently_recovered_inner_original_zeros=inside,independently_matched_outside_zeros=outside,mismatches=0)
    write('raw-replay',out);print(out)
if __name__=='__main__':main()
