import json
import sys
from pathlib import Path
import numpy as np
import polars as pl
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
sys.path.append('/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages')
import torch
from torch.nn import functional as F
from experiments.target_039.large_signal_search.organic_choices.origin.train import Origin
from experiments.target_039.large_signal_search.organic_choices.run import table_and_remap
from experiments.target_039.large_signal_search.choice_expert.evaluate import FIT_END,TUNE_END
from experiments.target_039.large_signal_search.view_escalation_pairs.data import HERE,WORK,HC,VAL,RAW_TRAIN,RAW_VAL,CUT
SEED=834215
def strata(z):
    hlen=(z['hx']>=0).sum(1);gap=abs(z['pi']-z['ni'])
    fields=[z['cat'],z['common_source'],np.digitize(gap,[2,4,7]),np.digitize(hlen,[6,12,16]),z['time']//172800,z['time']>=CUT]
    _,code=np.unique(np.column_stack(fields),axis=0,return_inverse=True)
    return code
def balance(z):
    cell=strata(z);o=z['pi']>z['ni'];r=np.random.default_rng(SEED)
    st=np.lexsort((r.random(len(o)),o,cell));c=cell[st]
    bound=np.r_[0,np.flatnonzero(np.diff(c))+1,len(st)]
    arr=[]
    for a,b in zip(bound[:-1],bound[1:]):
        v=st[a:b];p=v[o[v]];n=v[~o[v]];take=min(len(p),len(n))
        if take:arr.extend((p[:take],n[:take]))
    ix=np.sort(np.concatenate(arr));assert not np.bincount(cell[ix],weights=np.where(o[ix],1,-1)).any()
    return {k:v[ix] for k,v in z.items()}
def swap(code,uid,perm):
    seq=np.lexsort((perm,code));cell=code[seq];bounds=np.r_[0,np.flatnonzero(np.diff(cell))+1,len(seq)]
    out=np.full(len(uid),-1,'i4')
    for a,b in zip(bounds[:-1],bounds[1:]):
        ix=seq[a:b]
        for shift in [1,-1,2,-2,3,7]:
            alt=np.roll(ix,shift);ok=(uid[ix]!=uid[alt])&(out[ix]<0);out[ix[ok]]=alt[ok]
    return out
def fit():
    with np.load(WORK/'pairs.npz') as data:z=balance({k:data[k] for k in data.files})
    s=strata(z);mapper=swap(s,z['uid'],np.random.default_rng(28315).random(len(s)))
    assert (mapper>=0).all() and (z['cat']==z['cat'][mapper]).all() and (z['uid']!=z['uid'][mapper]).all()
    past=np.flatnonzero(z['time']<CUT);hold=np.flatnonzero(z['time']>=CUT)
    assert not np.intersect1d(z['uid'][past],z['uid'][hold]).size
    items=np.stack((z['left'],z['right']),axis=1)
    vec,(cand,hist)=table_and_remap(RAW_TRAIN,items,z['hx'])
    vec=vec.cuda(); ca=np.repeat(z['cat'][:,None],2,axis=1)
    def fetch(x):return torch.as_tensor(x,device='cuda').long()
    def context(rows):
        return (vec[fetch(hist[rows])],fetch(z['hc'][rows]).clamp_min(0),fetch(z['ht'][rows]).clamp_min(0),fetch(z['hs'][rows]).clamp_min(0),fetch(hist[rows])>0)
    def score(name,m,rows,wrong=False):
        x=vec[fetch(cand[rows])]
        if name=='item':return m.quality(F.normalize(x.float(),dim=-1)*(128**.5)).squeeze(-1)
        return m(context(mapper[rows] if name=='wrong' or wrong else rows),x,fetch(ca[rows]))[0]
    nets={};opt={}
    for name in ['real','wrong','item']:
        torch.manual_seed(SEED);nets[name]=Origin().cuda()
        opt[name]=torch.optim.AdamW(nets[name].parameters(),lr=.001,weight_decay=.015)
    rng=np.random.default_rng(SEED)
    for ep in range(3):
        order=rng.permutation(past)
        for at in range(0,len(order),512):
            j=order[at:at+512]
            for name,m in nets.items():
                m.train();torch.manual_seed(SEED+len(order)*ep+at)
                v=score(name,m,j)
                loss=F.softplus(v[:,1]-v[:,0]).mean()
                opt[name].zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt[name].step()
        for o in opt.values():o.param_groups[0]['lr']*=.65
        print('epoch',ep+1,'of 3',len(order),flush=True)
    preds={k:[] for k in [*nets,'real_with_wrong_at_inference']}
    for m in nets.values():m.eval()
    with torch.inference_mode():
        for at in range(0,len(hold),768):
            j=hold[at:at+768]
            for name,m in nets.items():preds[name].append(score(name,m,j).cpu().numpy())
            preds['real_with_wrong_at_inference'].append(score('real',nets['real'],j,wrong=True).cpu().numpy())
    orientation=z['pi'][hold]>z['ni'][hold]
    report={}
    for name,v in preds.items():
        a=np.concatenate(v);win=a[:,0]-a[:,1]
        report[name]={k:dict(pairs=int(sel.sum()),accuracy=float(np.mean((win[sel]>0)+.5*(win[sel]==0))),loss=float(np.logaddexp(0.,-win[sel]).mean())) for k,sel in [('all',np.ones(len(a),bool)),('positive_first',orientation),('positive_second',~orientation)]}
    for name,m in nets.items():torch.save(m.state_dict(),WORK/f'{name}.pt')
    result=dict(fit=len(past),held=len(hold),source_order_balance=float(orientation.mean()),overlap=0,source=report)
    (HERE/'training.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)
    del vec
    return nets
def query_data():
    cols=['item_id','item_id__embedding_idx','category_id','target']
    raw=pl.read_parquet(str(VAL/'*.parquet'),columns=['feed_id','user_id','timestamp',*cols,*HC]).sort('feed_id').with_row_index('q')
    rows=raw.select('feed_id','q',*cols).explode(*cols).sort('feed_id','item_id')
    hs=[np.full((len(raw),17),-1,'i4') for _ in HC]
    for j,h in enumerate(raw.select(HC).iter_rows()):
        seen=set();vecs=set();idx=[]
        for a,(id0,v) in enumerate(zip(h[0],h[1])):
            if id0<=0 or v<0 or v in vecs or id0 in seen:continue
            seen.add(id0);vecs.add(v);idx.append(a)
            if len(idx)==17:break
        for k in range(len(HC)):hs[k][j,:len(idx)]=np.asarray(h[k])[idx]
    f=rows['q'].to_numpy();cat=rows['category_id'].to_numpy();ids,inv=np.unique(f.astype('i8')*256+cat.astype('i8')+1,return_inverse=True);gf=ids//256;gc=ids%256-1
    u=raw['user_id'].to_numpy()[gf];u=np.where(u>0,u,-gf-1)
    t=raw['timestamp'].to_numpy()[gf];wave=np.where(t<=FIT_END,0,np.where(t<=TUNE_END,1,2))
    bins=np.digitize((hs[1][gf]>=0).sum(1),[6,12,16]);_,grp=np.unique(np.column_stack((gc,wave,bins)),axis=0,return_inverse=True)
    sham=swap(grp,u,np.random.default_rng(889).random(len(ids)))
    missing=sham<0
    if missing.any():
        _,relax=np.unique(np.column_stack((gc,wave)),axis=0,return_inverse=True)
        broad=swap(relax,u,np.random.default_rng(889).random(len(ids)));sham[missing]=broad[missing]
    # No cross-period substitute is used in a singleton category.
    donor=np.where(sham>=0,gf[sham.clip(0)],len(raw))
    assert not np.any(u[sham>=0]==u[sham[sham>=0]])
    hs=[np.vstack((x,np.full((1,17),-1,'i4'))) for x in hs]
    ix=rows[cols[1]].to_numpy()
    vectors,(cq,hq)=table_and_remap(RAW_VAL,ix,hs[1]);hs[1]=hq
    return rows,hs,vectors,cq,donor[inv],int((sham<0).sum())
def official(nets):
    rows,hs,vec,cq,wrong,missing=query_data();vec=vec.cuda()
    n=len(rows);f=rows['q'].to_numpy();cat=rows['category_id'].to_numpy();item=rows['item_id'].to_numpy()
    out={k:np.empty(n,'f4') for k in ['real','wrong','item','real_intrinsic','real_wrong']};ex=0
    def fetch(x):return torch.as_tensor(x,device='cuda').long()
    @torch.inference_mode()
    def scoring():
        nonlocal ex
        for at in range(0,n,1024):
            j=np.arange(at,min(at+1024,n));x=vec[fetch(cq[j,None])];c=fetch(cat[j,None]).clamp_min(0)
            y=nets['item'].quality(F.normalize(x.float(),dim=-1)*(128**.5)).squeeze(-1)
            out['item'][j]=y[:,0].cpu().numpy()
            for key,q in [('real',f[j]),('wrong',wrong[j])]:
                keep=(hs[1][q]>0)&(hs[1][q]!=cq[j,None])&(hs[0][q]!=item[j,None])
                if key=='real':ex+=int(np.any((hs[1][q]>0)&~keep,axis=1).sum())
                ix=np.argsort(~keep,axis=1,kind='stable')[:,:16];qq=q[:,None]
                mask=np.take_along_axis(keep,ix,axis=1)
                tup=(vec[fetch(hs[1][qq,ix])],fetch(hs[2][qq,ix]).clamp_min(0),fetch(hs[3][qq,ix]).clamp_min(0),fetch(hs[4][qq,ix]).clamp_min(0),fetch(mask)>0)
                val,quality=nets[key](tup,x,c);out[key][j]=val[:,0].cpu().numpy()
                if key=='real':out['real_intrinsic'][j]=quality[:,0].cpu().numpy()
                else:out['real_wrong'][j]=nets['real'](tup,x,c)[0][:,0].cpu().numpy()
    scoring()
    assert all(np.isfinite(sc).all() for sc in out.values())
    rows.select('feed_id','item_id','target').with_columns(*[pl.Series(k,v) for k,v in out.items()]).write_parquet(WORK/'val.parquet')
    print('official candidates',n,'exact_removed_on_rows',ex,'missing_swap_groups',missing,flush=True)
    (HERE/'inference.json').write_text(json.dumps(dict(rows=n,exact_removed_on_rows=ex,missing_swap_groups=missing),indent=2)+'\n')
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    nets=fit();official(nets)
