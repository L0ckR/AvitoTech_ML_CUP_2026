"""Independent float64 constrained linear solves for full, raw menus and histories."""
import numpy as np
from .stage import ARCHIVE,VAL,WORK,COMMON,CONDITIONAL,RAW_VAL,embeddings,permute,save


def normalize(x):
    f=x.astype('f8');return f/np.maximum(1,np.linalg.norm(f,axis=-1,keepdims=True))


def main():
    with np.load(VAL) as f:d={k:f[k] for k in ('offset','item','feed','cand_idx','hist_idx','hist_n','cat','user')}
    ff=np.repeat(d['feed'],np.diff(d['offset']));ix=np.lexsort((d['item'],ff));back=np.empty(len(ff),'i4');back[ix]=np.arange(len(ff))
    val=np.load(WORK/'val.npy',mmap_mode='r');tab=embeddings(RAW_VAL)
    maxerr=np.zeros(5);tested=0;max_constraint=0.
    seeds=np.random.default_rng(64873).choice(len(d['feed']),48,replace=False)
    for j in seeds:
        a,b=d['offset'][j:j+2];idx=d['cand_idx'][a:b];c=normalize(tab[idx.clip(0)]);c[idx<0]=0
        ok=np.flatnonzero(c.any(1));c=c[ok]
        if len(c)<2:continue
        seen=d['hist_idx'][j,:d['hist_n'][j]];h=normalize(tab[seen.clip(0)]);h[seen<0]=0;hmask=np.flatnonzero(h.any(1))
        u=normalize(d['user'][j]);m=len(c)
        K=np.exp((np.clip(c@c.T,-1,1)-1)*5);density=K.mean(1)
        y=np.zeros((m,4));active=np.zeros(4,bool)
        for k,w in enumerate([(hmask<4).astype('f8'),np.exp2(-hmask/32),np.ones(len(hmask))]):
            if w.sum()>0:
                y[:,k]=np.exp((c@h[hmask].T-1)*5)@(w/w.sum())
                active[k]=True
        if u.any():active[3]=True;y[:,3]=np.exp((c@u-1)*5)
        Qinput=y-density[:,None];Qinput[:,~active]=0
        # Production permutations use original float32 dot products to order close densities.
        sim=np.clip(c.astype('f4')@c.astype('f4').T,-1,1);np.fill_diagonal(sim,1)
        f32density=np.exp((sim.astype('f8')-1)*5).mean(1)
        per=permute(d['cat'][a:b][ok],f32density,d['item'][a:b][ok],int(d['feed'][j]))
        expected=[]
        for p in [np.arange(m),per]:
            mat=np.zeros((m+1,m+1));mat[:-1,:-1]=K[p][:,p]+np.eye(m)*.2
            mat[m,:m]=1;mat[:m,m]=1
            sol=np.linalg.solve(mat,np.vstack([Qinput,np.zeros(4)]))[:m]
            diag=np.linalg.inv(mat).diagonal()[:m]
            expected.extend([sol,sol/diag[:,None]])
            max_constraint=max(max_constraint,float(abs(sol.sum(0)).max()))
        x=val[back[a:b][ok]]
        s=len(COMMON);t=s+len(CONDITIONAL)
        actual=[x[:,s:s+4],x[:,s+4:s+8],x[:,t:t+4],x[:,t+4:t+8],x[:,4:8]]
        for k,(v,ref) in enumerate(zip(actual,[*expected,y])):maxerr[k]=max(maxerr[k],float(abs(v-ref).max()))
        tested+=m
    assert max(maxerr)<5e-4
    save('audit',dict(sampled_slates=len(seeds),valid_rows=tested,max_abs_error_coef_residual_true_then_sham_then_rawmean=maxerr.tolist(),max_zero_sum_residual=max_constraint))


if __name__=='__main__':main()
