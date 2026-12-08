"""Condition on one revealed item or integrate over the original Public choice probabilities."""
import numpy as np
from .data import WORK,ARCHIVE,NA,NO,Shard,parts,vectors,candidate,relations,save,hash64

KEYS=('real','real_fake','sham')
NC=NA+NO


def replacements(a,cat,public,ids):
    out=[]
    for j in a:
        ix=np.flatnonzero((cat==cat[j])&(ids!=ids[j]))
        if len(ix):
            h=hash64(ids[ix].astype('u8')+np.uint64(ids[j]))
            out.append(ix[np.lexsort((h,abs(public[ix]-public[j])))[0]])
        else:out.append(j)
    return np.array(out,'i4')


def model_logits(c,anchors,model):
    raw=relations(c,anchors)
    pred={}
    for k in ('real','sham'):
        xx=np.clip((raw-model[k+'_center'][NC:])/model[k+'_scale'][NC:],-6,6)
        pred[k]=xx@model[k+'_coef'][NC:]
    return pred


def table(mat,lookup,anchor,repl):
    scores=mat[lookup[repl]].copy()
    j=np.arange(len(anchor));scores[j,repl]=mat[lookup[anchor],repl]
    return scores


def aggregate(public,anchors,cond):
    # denom(null) additionally removes the varying LOO risk-set size.
    z=cond.astype('f8')+public[None,:]
    z[np.arange(len(anchors)),anchors]=-np.inf
    ex=np.exp(z-z.max(1,keepdims=True));ex/=ex.sum(1,keepdims=True)
    w=np.exp(public[anchors]-np.max(public[anchors]));w/=w.sum()
    return w.astype('f8')@ex


def main():
    d=np.load(ARCHIVE);i,b,f,off,y=(d[k] for k in ('i','b','f','off','y'))
    keys=f[off[:-1]];nfeed=len(keys);seen=np.zeros(nfeed,bool)
    model=np.load(WORK/'model.npz');bank=vectors('val')
    out={lab+'_'+k:np.zeros(len(f),'f4') for lab in ('observed','unknown') for k in KEYS}
    valid=np.zeros(nfeed,bool);seed=np.full(nfeed,-1,'i4');coverage=np.zeros(nfeed,'f4')
    for part in parts('val'):
        sh=Shard('val',part)
        for g,feed in enumerate(sh.feed):
            n=int(sh.size[g]);j=np.searchsorted(keys,feed);rr=np.arange(off[j],off[j+1])
            assert keys[j]==feed and not seen[j];seen[j]=True
            base=b[rr].astype('f8');ids=i[rr]
            sl=slice(sh.offset[g],sh.offset[g+1]);slots=np.argsort(sh.iid[sl],kind='stable')
            np.testing.assert_array_equal(sh.iid[sl][slots],ids)
            if n<2:continue
            c=candidate(sh,g,slots,bank)
            top=np.lexsort((ids,-base))[:16]
            pp=np.exp(base-base.max());coverage[j]=pp[top].sum()/pp.sum()
            wrong=replacements(top,c['cat'],base,ids)
            def predict_anchors(anchors,fakes):
                all_anchors=np.unique(np.r_[anchors,fakes]);lookup=np.full(n,-1,'i4')
                lookup[all_anchors]=np.arange(len(all_anchors))
                logits=model_logits(c,all_anchors,model)
                return {'real':logits['real'][lookup[anchors]],'real_fake':table(logits['real'],lookup,anchors,fakes),
                        'sham':table(logits['sham'],lookup,anchors,fakes)}

            den=aggregate(base,top,np.zeros((len(top),n),'f4'))
            for k,contribution in predict_anchors(top,wrong).items():
                mix=aggregate(base,top,contribution)
                corrective=np.log(mix/den)
                assert np.isfinite(corrective).all()
                out['unknown_'+k][rr]=corrective
            # Compute the fully label-blind channels before consulting the official outcomes.
            plus=np.flatnonzero(y[rr])
            if len(plus)>=2:
                hh=hash64((np.uint64(feed)<<np.uint64(32))+ids[plus].astype('u8')+np.uint64(728239))
                a=plus[hh.argmin()]
                fo=replacements([a],c['cat'],base,ids)[0]
                if fo!=a:
                    valid[j]=True;seed[j]=rr[a]
                    for k,contribution in predict_anchors(np.array([a]),np.array([fo])).items():
                        out['observed_'+k][rr]=contribution[0]
    assert seen.all()
    np.savez(WORK/'val.npz',**out,valid=valid,seed=seed,mass=coverage)
    print('inference',len(f),int(valid.sum()),float(coverage.mean()),flush=True)


if __name__=='__main__':main()
