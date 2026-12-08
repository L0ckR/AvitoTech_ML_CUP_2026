import json
import sys
from pathlib import Path
import numpy as np
import polars as pl
from scipy.stats import pearsonr
BASE=Path(__file__).resolve().parents[4];sys.path.insert(0,str(BASE))
sys.path.append('/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages')
import torch
from experiments.target_039.large_signal_search.choice_audience_density.data import HERE,WORK,ARCH
from experiments.target_039.large_signal_search.market.graph import embeddings,RAW_TRAIN,RAW_VAL
from experiments.target_039.large_signal_search.choice_expert.evaluate import components,KEYS
from experiments.target_039.large_signal_search.organic_choices.evaluate import baselines
from experiments.target_039.large_signal_search.exact_covisits.recent.evaluate import arrays
from experiments.target_039.large_signal_search.exact_covisits.recent.release import apply,HERE as EXACT
from experiments.target_039.large_signal_search.exact_covisits.release.features import VAL
from experiments.target_039.large_signal_search.conditional_audience.fit import unit
DIM=80
M=1+55+3+DIM;P=M+DIM
def cuda(v):return torch.from_numpy(np.ascontiguousarray(v)).to('cuda')
def unitgpu(x):return torch.nn.functional.normalize(x.float(),dim=-1)
def predcorr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if x.std()>1e-8 and y.std()>1e-8 else 0.
def archive(phase):
    b=pl.read_parquet(WORK/f'{phase}-bank.parquet');d=pl.read_parquet(WORK/f'{phase}-source.parquet')
    docs=np.load(ARCH/'buyers.npy',mmap_mode='r')
    item=torch.tensor(np.asarray(embeddings(RAW_TRAIN)[b['ix'].to_numpy()]),device='cuda')
    pu=unitgpu(cuda(docs[b['positive'].to_numpy()]));nu=unitgpu(cuda(docs[b['negative'].to_numpy()]))
    valid=((pu.norm(dim=1)>0)&(nu.norm(dim=1)>0)&(item.abs().amax(1)>0)).cpu().numpy()
    a,b0=parts(d);d=d.filter(pl.Series(valid[a]&valid[b0]))
    sign=(b['item_id'].hash(seed=927724).to_numpy()%2).astype('f4')*2-1
    return dict(item=unitgpu(item),valid=valid,ids=b['item_id'].to_numpy(),cat=cuda(b['category_id'].to_numpy().clip(0,54).astype('i8')),delta=pu-nu,mean=(pu+nu)*.5,sham=cuda(sign),edges=d)
def parts(z):
    a,b=z['w'].to_numpy(),z['w_b'].to_numpy()
    return a,b
def encode(v,center,proj):return torch.tanh(2*(v-center)@proj)
def feat(bank,a,b):
    a=cuda(a.astype('i8'));b=cuda(b.astype('i8'))
    v,w=bank['v'][a],bank['v'][b];h,i=bank['h'][a],bank['h'][b]
    cat=torch.nn.functional.one_hot(bank['cat'][a],55)
    cos=(v*w).sum(1)
    x=torch.cat((torch.ones_like(cos[:,None]),cat,cos[:,None],cos[:,None]**2,cos[:,None]**3,(h+i)*.5,h*i),dim=1)
    r=(bank['delta'][a]*bank['delta'][b]).sum(1)
    y=torch.stack((r,r*bank['sham'][a]*bank['sham'][b],(bank['mean'][a]*bank['mean'][b]).sum(1)),dim=1)
    return x,y,cos
def fit(bank,a,b):
    xtx=torch.zeros((P,P),dtype=torch.float64,device='cuda');xty=torch.zeros((P,3),dtype=torch.float64,device='cuda')
    for at in range(0,len(a),4096):
        ix=slice(at,at+4096);x,y,_=feat(bank,a[ix],b[ix]);xtx+=(x.T@x).double();xty+=(x.T@y).double()
    def solve(n):
        xx=xtx[:n,:n];mean2=xx.diag()/len(a)
        reg=.004*len(a)*torch.clamp(mean2,min=.01)
        reg[0]=1e-5
        return torch.linalg.solve(xx+torch.diag(reg),xty[:n]).float()
    full=solve(P);prior=solve(M)
    coeff=full.clone();coeff[:M]-=prior
    return full,prior,coeff
def outputs(bank,a,b,full,prior):
    ys=[];hs=[];bs=[];cs=[]
    for at in range(0,len(a),4096):
        ix=slice(at,at+4096);x,y,cos=feat(bank,a[ix],b[ix])
        ys.append(y.cpu().numpy());hs.append((x@full).cpu().numpy());bs.append((x[:,:M]@prior).cpu().numpy());cs.append(cos.cpu().numpy())
    return tuple(np.concatenate(k) for k in (ys,hs,bs,cs))
def matcheval(z,cos,y,pred,r0):
    a,b=parts(z);doc=z['doc'].to_numpy()
    key=np.column_stack((np.r_[doc,doc],np.r_[a,b],np.floor(np.r_[cos,cos]/.05).astype('i4')))
    _,group=np.unique(key,axis=0,return_inverse=True)
    order=np.lexsort((np.r_[b,a],group));groups=group[order]
    start=np.r_[0,np.flatnonzero(np.diff(groups))+1];n=np.diff(np.r_[start,len(order)])
    sel=start[n>=2];ix,jx=order[sel]%len(a),order[sel+1]%len(a)
    assert np.all(abs(cos[ix]-cos[jx])<=.051)
    # Every row below holds anchor A and source menu and category fixed; other members have a similar original cosine.
    d=y[ix,0]-y[jx,0]
    def acc(s):return float(np.mean(((s[ix]-s[jx])*d>0)+.5*((s[ix]-s[jx])*d==0)))
    return dict(pairs=len(ix),anchor_menus=len(np.unique(doc[ix])),mean_cos_gap=float(np.mean(abs(cos[ix]-cos[jx]))),
                actual_full=acc(pred[:,0]),actual_increment=acc((pred-r0)[:,0]),matched_sham=acc((pred-r0)[:,1]),exposure_increment=acc((pred-r0)[:,2]),raw_cosine=acc(cos))
def source():
    tr=archive('early');te=archive('late')
    center=tr['item'][cuda(tr['valid'])].mean(0)
    projection=cuda(np.random.default_rng(78765).normal(size=(128,DIM)).astype('f4'))
    for bank in [tr,te]:bank['v']=bank['item'];bank['h']=encode(bank['v'],center,projection)
    edges=tr['edges'].unique(['w','w_b'],maintain_order=True);aa,bb=parts(edges)
    weights,prior,df=fit(tr,aa,bb)
    yy,pp,rr,cos=outputs(tr,aa,bb,weights,prior);inc=pp-rr
    scale=np.std(inc,axis=0,dtype='f8').clip(.0001)
    trpairs=(tr['ids'][aa].astype('i8')<<32)+tr['ids'][bb];trainid=np.unique(np.r_[tr['ids'][aa],tr['ids'][bb]])
    ea=te['edges'];a,b=parts(ea);yy,pp,rr,cos=outputs(te,a,b,weights,prior)
    raw=ea.with_row_index('src').unique(['w','w_b'],maintain_order=True)['src'].to_numpy()
    seen=np.isin((te['ids'][a].astype('i8')<<32)+te['ids'][b],trpairs)
    unseen=~np.isin(te['ids'][a],trainid)&~np.isin(te['ids'][b],trainid)
    res={}
    for label,ix in [('all',raw),('new_pair',raw[~seen[raw]]),('both_unseen',raw[unseen[raw]])]:
        target=yy[ix,0];s={}
        for q,tag in enumerate(['real','sham','exposure']):
            lo,hi=rr[ix,q],pp[ix,q]
            s[tag]=dict(full_cor=predcorr(hi,target),marginal_cor=predcorr(lo,target),increment_cor=predcorr(hi-lo,target),
               own_mse=float(np.mean((hi-yy[ix,q])**2)),own_prior_mse=float(np.mean((lo-yy[ix,q])**2)))
        res[label]=dict(unique_pairs=len(ix),cosine_corr=predcorr(cos[ix],target),results=s)
    res['matched_slate_comparisons']=matcheval(ea,cos,yy,pp,rr);res['fitted_source_std']=scale.tolist();res['fitted_pairs_with_complete_vectors']=len(aa)
    (HERE/'source-learning.json').write_text(json.dumps(res,indent=2)+'\n')
    print('source-score',res['matched_slate_comparisons'],flush=True)
    return center,projection,df,cuda(scale.astype('f4'))
@torch.inference_mode()
def official(center,projection,diff,scale):
    raw,_,_,models,_=baselines();k,old,new=arrays('val');key=['feed_id','item_id']
    assert k.cast(raw.select(key).schema).equals(raw.select(key))
    f=raw['feed_id'].to_numpy();base=apply(models['choice_release'],old,new,f,json.loads((EXACT/'submission.json').read_text())['calibration'])
    z=(pl.read_parquet(str(VAL/'*.parquet'),columns=key+['category_id','item_id__embedding_idx']).explode('item_id','category_id','item_id__embedding_idx')
       .sort(key).with_row_index('r'))
    assert z.select(key).cast(raw.select(key).schema).equals(raw.select(key))
    ix=z['item_id__embedding_idx'].to_numpy();v=embeddings(RAW_VAL)
    gr=z.filter((pl.col('item_id__embedding_idx')>=0)&(pl.col('category_id')>=0)).group_by('feed_id','category_id').agg('r').with_columns(pl.col('r').list.len().alias('n')).filter(pl.col('n')>=2)
    out=np.zeros((len(f),4),'f4');cov=np.zeros(len(f),'i4')
    nn=gr['n'].to_numpy();bucket=np.ceil(np.log2(nn)).astype('i4');cat=gr['category_id'].to_numpy();members=gr['r'].to_list()
    for bn in np.unique(bucket):
        group=np.flatnonzero(bucket==bn)
        bs=min(256,max(3,int(1_000_000/(2**(2*bn)))))
        for at in range(0,len(group),bs):
            gg=group[at:at+bs];n=nn[gg];width=int(n.max());r=np.zeros((len(gg),width),'i4')
            for j,g in enumerate(gg):r[j,:n[j]]=members[g]
            valid=cuda(np.arange(width)[None,:]<n[:,None]);vec=unitgpu(cuda(np.asarray(v[ix[r]])));h=encode(vec,center,projection)
            sim=vec@vec.transpose(1,2)
            # Row concentration among other real candidate offerings, accounting for original base logits.
            present=valid[:,None,:]&valid[:,:,None]&~torch.eye(width,dtype=torch.bool,device='cuda')[None,:,:]
            incu=cuda(base[r]);comp=(incu[:,None,:]-incu[:,:,None]).clamp(-6,6)
            weight=((8*(sim-.85)).clamp(-20,3)+comp).exp()*present
            old=weight.sum(2).log1p();ans=[]
            for j in range(3):
                g=diff[:,j]
                marg=.5*(h@g[59:M]);cc=g[0]+g[1+cuda(cat[gg].astype('i8'))]
                output=cc[:,None,None]+sim*g[56]+sim.square()*g[57]+sim**3*g[58]+marg[:,None,:]+marg[:,:,None]+(h*g[M:])@h.transpose(1,2)
                adj=(output/scale[j]).clamp(-2,2)
                ans.append((weight*adj.exp()).sum(2).log1p()-old)
            ans.append(old)
            keep=valid.cpu().numpy();out[r[keep]]=torch.stack(ans,2).cpu().numpy()[keep]
            cov[r[keep]]=np.broadcast_to(n[:,None]-1,keep.shape)[keep]
    assert np.isfinite(out).all()
    raw.select(KEYS).with_columns(*[pl.Series(n,out[:,j]) for j,n in enumerate(['real','sham','exposure','cosine'])],pl.Series('competitors',cov)).write_parquet(WORK/'official.parquet')
    print('scored',len(f),'available',int((cov>0).sum()),flush=True)
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode():
        model=source();official(*model)
if __name__=='__main__':main()
