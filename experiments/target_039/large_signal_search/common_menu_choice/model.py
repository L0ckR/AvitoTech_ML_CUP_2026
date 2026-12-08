"""Estimate profile expected from the whole display, then fit only on crossed realized choices."""
import json
import numpy as np
from scipy import sparse,linalg
from scipy.optimize import minimize
from scipy.special import expit
from .pairs import normalize
from .data import HERE,WORK,TOPICS,CUTOFF

def menu_input(mat,length):
    m=normalize(mat);un=m.copy();un.data=np.sqrt(un.data)
    def reduce(groups,n):
        v=sparse.coo_matrix((np.ones(TOPICS,'f4'),(np.arange(TOPICS),groups)),shape=(TOPICS,n)).tocsr()
        z=m@v;z.data=np.sqrt(z.data);return z
    cat=reduce(np.arange(TOPICS)//64,54);sid=reduce(np.arange(TOPICS)%64,64)
    one=sparse.csr_matrix(np.column_stack((np.ones(len(length)),np.log1p(length)/4)).astype('f4'))
    return sparse.hstack([un,cat,sid,one],format='csr'),sparse.hstack([cat,one],format='csr')

def projection(x,v,b,fit,fold):
    avg=np.zeros((len(v.indptr)-1,b.shape[1]),'f4');out=np.zeros_like(b);sz=x.shape[1]
    for k in (0,1):
        rows=fit&(fold==k);xx=x[rows];mean=b[rows].mean(0,dtype='f8').astype('f4')
        gram=(xx.T@xx).toarray();gram.flat[::sz+1]+=4
        weight=linalg.cho_solve(linalg.cho_factor(gram,check_finite=False),xx.T@(b[rows]-mean),check_finite=False)
        hold=fit&~rows;out[hold]=x[hold]@weight+mean
        out[~fit]+=(x[~fit]@weight+mean)*.5;avg+=(v@weight+mean)*.5
    return out,avg

def latent():
    d=dict(np.load(WORK/'train.npz'));valid=dict(np.load(WORK/'val.npz'));fit=d['ts']<CUTOFF;center=d['buyer'][fit].mean(0,dtype=float).astype('f4')
    blocks=[]
    for off in (0,128):
        b=d['buyer'][fit,off:off+128]-center[off:off+128]
        ev,V=np.linalg.eigh(b.T@b/len(b));blocks.append(V[:,-40:]/np.sqrt(ev[-40:].clip(.00015)))
    axes=linalg.block_diag(*blocks).astype('f4')
    x=(d['buyer']-center)@axes;v=(valid['buyer']-center)@axes
    menus=menu_input(sparse.load_npz(WORK/'count.npz'),d['size']);mval=menu_input(sparse.load_npz(WORK/'val-count.npz'),valid['size'])
    fold=((d['uid'].astype('u8')*11400714819323198485)>>63).astype('i1')
    report={}
    for k,(data,val_data) in enumerate(zip(menus,mval)):
        guess,val_guess=projection(data,val_data,x,fit,fold);tag=['full_menu','category_only'][k]
        # Targets are held-out standardized principal directions in user and recent-history vectors.
        report[tag]={}
        for name,idx in [('user',slice(0,40)),('history',slice(40,80))]:
            y=x[~fit,idx]; yy=guess[~fit,idx];report[tag][name]=float(1-np.square(y-yy).sum(dtype=float)/np.square(y).sum(dtype=float))
        if k==0:
            np.savez(WORK/'latent.npz',raw=x,common=guess,val_raw=v,val_common=val_guess)
    (HERE/'reconstruction.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)

def design(x,y):
    n=len(x);rr=np.tile(np.arange(n,dtype='i4'),6)
    cc=np.concatenate([x,y,TOPICS+x//64,TOPICS+y//64,TOPICS+54+x%64,TOPICS+54+y%64])
    return sparse.coo_matrix((np.repeat(np.array([1,-1,1,-1,1,-1],'f4'),n),(rr,cc)),shape=(n,TOPICS+54+64)).tocsr()

def fit_weights(contrast,net,exposure,mask,seed):
    rows=np.flatnonzero(mask);S=net[rows];ctx=contrast[rows];P=exposure[rows].astype('f4')
    rng=np.random.default_rng(seed);nr,nfeat=S.shape;dim=ctx.shape[1]
    cats=np.arange(nfeat)>=TOPICS
    # Per-parameter pooling. The supply nuisance term models the difference between logged presentation opportunities.
    reg=np.where(cats,48.,18.).astype('f4');f=np.zeros((nfeat,dim),'f4');b=np.zeros(P.shape[1],'f4')
    z=np.r_[f.ravel(),b]
    def cost(flat):
        w=flat[:-len(b)].astype('f4').reshape(nfeat,dim);a=flat[-len(b):].astype('f4')
        m=np.einsum('ij,ij->i',S@w,ctx)+P@a;g=-expit(-m);dw=S.T@(g[:,None]*ctx)+reg[:,None]*w
        loss=np.logaddexp(0,-m).sum(dtype='f8')+.5*np.sum(reg[:,None]*w*w,dtype='f8')+.5*25*float(a@a)
        return loss/len(rows),np.r_[dw.ravel(),P.T@g+25*a].astype(float)/len(rows)
    ans=minimize(cost,z,jac=True,method='L-BFGS-B',options=dict(maxiter=220,maxcor=10,ftol=5e-7,gtol=3e-6));return ans.x[:-len(b)].reshape(nfeat,dim).astype('f4'),ans.x[-len(b):].astype('f4'),dict(iterations=ans.nit,loss=float(ans.fun),converged=bool(ans.success))

def main():
    lat=dict(np.load(WORK/'latent.npz'));p=dict(np.load(WORK/'crossover.npz'));a,b,x,y=p['rows'].T;held=p['held'];s=design(x,y);feed=np.load(WORK/'val.npz')
    vrow=feed['row'];vtopic=feed['topic'];prop=p['properties'];observed=prop[:,1:3];rng=np.random.default_rng(62801);flip=rng.choice(np.array([-1,1],'f4'),len(a));outputs={};summ={};witness={}
    owner=lat['raw']; common=lat['common'];own=owner-common
    def acc(m,mask):return float(np.mean((m[mask]>0)+.5*(m[mask]==0)))
    for name,data,vdata in [('personal_residual',own,lat['val_raw']-lat['val_common']),('raw_profile',owner,lat['val_raw']),('slate_predicted_profile',common,lat['val_common']),('permuted_personal',own,lat['val_raw']-lat['val_common'])]:
        context=data[a]-data[b];traincontext=context if name!='permuted_personal' else context*flip[:,None]
        weight,exp,note=fit_weights(traincontext,s,observed,~held,91620)
        functional=weight[:TOPICS]+weight[TOPICS+np.arange(TOPICS)//64]+weight[TOPICS+54+np.arange(TOPICS)%64]
        margin=np.einsum('ij,ij->i',functional[x]-functional[y],context)
        scores=np.zeros(len(vrow),'f4'); 
        for j in range(0,len(vrow),16384):
            sl=slice(j,j+16384);t=vtopic[sl];user=vdata[vrow[sl]];scores[sl]=np.where(t>=0,np.einsum('ij,ij->i',functional[t.clip(0)],user),0)
        outputs[name]=scores;witness[name]=margin;with_exp=margin+observed@exp
        summ[name]={'fit':note,'logged_supply_coefficients':exp.tolist(),'choice_no_supply':acc(margin,held),'choice_with_supply':acc(with_exp,held),'matched_supply_only':acc(observed@exp,held)}
    rec=lat['common'][a]-lat['common'][b];direction=lat['raw'][a]-lat['raw'][b]
    summ['held_buyer_assignment_from_menu']=acc((rec*direction).sum(1),held)
    strict=held&(prop[:,0]>=.9)&(np.abs(prop[:,1])<=.4)
    def strict_statistics(mask):
        return dict(pairs=int(mask.sum()),models={k:dict(correct=int(np.sum(m[mask]>0)),tied=int(np.sum(m[mask]==0)),accuracy=acc(m,mask)) for k,m in witness.items()},
                    supply_accuracy=acc(observed[:,0],mask),menu_to_buyer_accuracy=acc((rec*direction).sum(1),mask))
    summ['slices']={'later_all':strict_statistics(held),'very_similar_menus':strict_statistics(strict),
                    'similar_counts_and_exposure':strict_statistics(held&(np.abs(prop[:,1])<=.1)&(np.abs(prop[:,2])<=.25)),
                    'tighter_expected_exposure':strict_statistics(held&(np.abs(prop[:,1])<=.05)),
                    'matched_exposure_and_close_global_menus':strict_statistics(held&(np.abs(prop[:,1])<=.2)&(np.abs(prop[:,2])<=.25)&(prop[:,0]>=.75))}
    # Preserve buyer-independent margins for a separate raw-choice replay.
    np.savez(WORK/'witness-scores.npz',**witness)
    np.savez(WORK/'val-scores.npz',**outputs)
    (HERE/'source.json').write_text(json.dumps(summ,indent=2)+'\n');print(summ,flush=True)

if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='latent':latent()
    else:main()
