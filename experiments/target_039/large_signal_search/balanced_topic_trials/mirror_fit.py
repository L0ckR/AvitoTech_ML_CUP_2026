"""Utility that maximizes the conditional likelihood of assigning two opposite choices to two buyers."""
import json
import numpy as np
import polars as pl
from scipy.special import expit
from scipy.optimize import minimize
from .model import WORK,HERE,read,evaluate
def design(z,arm):
    a=z[:,:,:18];stock=a[:,:,:15]
    g=[stock,np.sqrt(np.maximum(stock,0)),stock[:,:,[0,1,2,3,4]]*stock[:,:,11:12]]
    if arm!='stock':
        p=z[:,:,58:98] if arm=='sham' else z[:,:,18:58]
        if arm=='no_sequence':p=p[:,:,:28]
        p=np.clip(p,-15,15)
        g.extend([p,np.sign(p)*np.sqrt(np.abs(p)),p*stock[:,:,11:12],p*(stock[:,:,5:6]-.5),p*(stock[:,:,2:3]-.5)])
        # Effects specific to whether the displayed alternatives are within the same broad category.
        same=(a[:,0,15]==a[:,1,15])[:,None,None]
        g.append(p*same)
    xx=np.concatenate(g,axis=2);return xx[:,0]-xx[:,1]
def learn(z,df,arm,mask):
    m=df.filter(pl.Series(mask));a,b=[m[k].to_numpy() for k in ['positive','negative']]
    x=design(z[a],arm)-design(z[b],arm);scale=x.std(0).clip(.05);x=(x/scale).astype('f8')
    def loss(w):
        raw=x@w;return np.logaddexp(0,-raw).mean()+.014*np.dot(w,w),x.T@(-expit(-raw))/len(x)+.028*w
    res=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':150})
    assert res.success
    return res.x/scale
def infer(z,tag,theta,rows):
    arr=[]
    for a in range(0,len(rows),16000):
        r=rows[a:a+16000];arr.append(design(z[r],tag)@theta)
    return np.concatenate(arr).astype('f4')
def main():
    tr,z=read('source');val,v=read('val')
    m=pl.read_parquet(WORK/'mirror-balanced.parquet');special=pl.read_parquet(WORK/'mirror-identical.parquet')
    e=~m['late'].to_numpy();out={};scores={}
    for tag in ['stock','real','sham','no_sequence']:
        half=learn(z,m,tag,e);ww=learn(z,m,tag,np.ones(len(m),bool));np.save(WORK/('mirror-'+tag+'.npy'),ww)
        scores[tag]=infer(v,tag,ww,np.arange(len(val)));hold={}
        for k,df in [('matched',m),('identical',special)]:
            d=df.filter(pl.col('late'));a,b=[d[c].to_numpy() for c in ['positive','negative']]
            aa=infer(z,tag,half,a);bb=infer(z,tag,half,b);dif=aa-bb
            hold[k]=dict(pairs=len(d),match_accuracy=float(((dif>0)+.5*(dif==0)).mean()),within_accuracy=float((np.r_[aa,-bb]>0).mean()),
                         match_loss=float(np.logaddexp(0.,-dif).mean()))
        out[tag]=hold
    print(out,flush=True);np.savez(WORK/'mirror-val.npz',**scores)
    evaluate(val,scores,out,'mirror-results.json')
if __name__=='__main__':main()
