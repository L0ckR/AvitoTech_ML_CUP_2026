"""Reconstruct strict parent logits outside each held fold to fit residual features conditionally."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ..dec05_competitors import fit as parent
from ..dec04_readout.ridge import fisher,pair_fisher,fit,score,zscore
from ..fdx_pilot import blend,verify
from ..fdx_pilot.adapt import temporal_split
from .evaluate import STRONG,OUT,FLAT,columns,matrix,scores

ARMS=('meta','inductive','local','shuffled')
METHOD={'list':fisher,'pair':pair_fisher}
STEPS=(0.,.125,.4,.8)

def solve(st,c,ridge=1.):
    H,g,num=st
    return fit((H[np.ix_(c,c)],g[c],num),len(c),ridge)

def run():
    t,n,raw,allx,index=parent.design('ep2','val',placebo=False)
    ctrl=allx[:,index['control']].copy(order='C');del allx
    x=matrix('val',n)
    tab,group,keys=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),tab,group,keys)
    y=labels['target'].to_numpy()
    user=t['user_id'].to_numpy();feed=t['feed_id'].to_numpy();buyers=np.where(user>0,user,-1-feed.astype('i8'))
    un,ii=np.unique(buyers,return_inverse=True)
    fold=(np.random.default_rng(20261205).permutation(len(un))%5)[ii]
    tt,_,testkeys=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
    tn=tt['M'].to_numpy().astype('i8')
    tu=tt['user_id'].to_numpy()
    allow=~np.isin(user,tu[tu>0]);past=np.zeros(len(t),bool);past[temporal_split()[1]]=True
    masks={k:v for k,v in blend.wave_masks(t).items() if k in ('all','early','late')}
    tune=masks['early']&allow&~np.isin(user,user[masks['late']&(user>0)])
    strict,files,_=STRONG['strict'];ov,fv=[np.load(strict/file) for file in files[:2]]
    cfg=json.loads((strict/'metrics.json').read_text())['configs']['control']
    parents={k:[] for k in ('past','all')}
    for tag,keep in [('past',past),('all',allow)]:
        for k in range(5):parents[tag].append(fisher(ctrl,raw,y,n,keep&(fold==k)))
    def conditional_base(k,tag):
        st=tuple(sum(s[j] for i,s in enumerate(parents[tag]) if i!=k) for j in range(3))
        cc=cfg[k+1]
        w=cc['alpha']*fit(st,ctrl.shape[1],cc['ridge'])
        return raw+ctrl@w
    preds={arm:{'oof':np.zeros_like(ov),'temporal':np.zeros_like(fv),'weights':[],'folds':[]} for arm in ARMS}
    for k in range(-1,5):
        e=tune if k<0 else tune&(fold!=k)
        hist=past if k<0 else past&(fold!=k)
        oof=allow if k<0 else allow&(fold!=k)
        held=(masks['early']|masks['late']) if k<0 else (fold==k)
        if k>=0 and np.intersect1d(buyers[held],buyers[oof]).size:
            raise ValueError('Outer buyer contamination')
        target=conditional_base(k,'past')
        final=target if k<0 else conditional_base(k,'all')
        ref=fv if k<0 else ov
        # The original fixed parent was trained with deterministic float32 block reductions.
        err=float(np.max(np.abs(final[held[group]]-ref[held[group]])))
        if err>3e-4:raise ValueError(f'Could not reproduce parent fold {k}: {err}')
        train={method:fn(x,target,y,n,hist) for method,fn in METHOD.items()}
        freeze=train if k<0 else {method:fn(x,final,y,n,oof) for method,fn in METHOD.items()}
        rr=e[group];ns=n[e];xx=x[rr];aa=target[rr];yy=y[rr]
        baseline=float(score(ns,yy,aa).mean())
        for arm in ARMS:
            c=columns(arm)
            best=(baseline,0.,'list')
            for method in METHOD:
                diff=xx[:,c]@solve(train[method],c)
                for step in STEPS[1:]:
                    metric=float(score(ns,yy,aa+step*diff).mean())
                    if metric>best[0]:best=(metric,step,method)
            metric,step,method=best
            w=step*solve(freeze[method],c)
            hh=held[group];vec=preds[arm];tag='temporal' if k<0 else 'oof'
            vec[tag][hh]=x[hh][:,c]@w
            if k>=0:vec['weights'].append(w)
            vec['folds'].append({'outer':k,'objective':method,'step':step,'clean_early':metric,
                                 'parent_error':err,'fit_slates':int((hist if k<0 else oof).sum())})
        print('fold',k,'origin_error',err,{a:(p['folds'][-1]['objective'],p['folds'][-1]['step']) for a,p in preds.items()},flush=True)
    report={'folds':{a:v['folds'] for a,v in preds.items()},'anchors':{}}
    def scales(a,size):
        g=np.repeat(np.arange(len(size)),size);start=size.cumsum()-size
        mu=np.add.reduceat(a.astype('f8'),start)/size
        return np.maximum(np.sqrt(np.add.reduceat((a-mu[g])**2,start)/size),1e-5)[g].astype('f4')
    for fam,(folder,sources,_) in STRONG.items():
        aa,ff=[np.load(folder/file) for file in sources[:2]]
        scale_o,scale_f=(1.,1.) if fam=='strict' else (scales(aa,n)/scales(ov,n),scales(ff,n)/scales(fv,n))
        base_o=score(n,y,aa);base_f=score(n,y,ff)
        entry={'control':{'all':float(base_o.mean()),'late':float(base_f[masks['late']].mean())},'arms':{}}
        per={}
        for arm,data in preds.items():
            po=aa+scale_o*data['oof'];pf=ff+scale_f*data['temporal']
            a=scores.official_report(labels,po,t,group,{'all':masks['all']})[0]['all']
            ft=scores.official_report(labels,pf,t,group,{'early':masks['early'],'late':masks['late']})[0]
            co,cf=score(n,y,po),score(n,y,pf);late=masks['late']
            rec={'all':a,'forward':ft,'clean_early':float(cf[tune].mean()),'vs_anchor':{'all':blend.pair(co,base_o,user,feed),'late':blend.pair(cf[late],base_f[late],user[late],feed[late])}}
            entry['arms'][arm]=rec;per[arm]=(co,cf)
            print(fam,arm,a,ft,flush=True)
        for tag,new,old in [('content_vs_meta','inductive','meta'),('local_vs_content','local','inductive'),('local_vs_shuffled','local','shuffled')]:
            co,cf=per[new];ro,rf=per[old];late=masks['late']
            entry[tag]={'all':blend.pair(co,ro,user,feed),'late':blend.pair(cf[late],rf[late],user[late],feed[late])}
        best=max(('inductive','local'),key=lambda a:entry['arms'][a]['clean_early'])
        r=entry['arms'][best]
        # Release only the early-selected content candidate that adds value beyond metadata and the untouched parent.
        entry['selected']=best
        entry['release']=bool(r['clean_early']>max(float(base_f[tune].mean()),entry['arms']['meta']['clean_early']) and
                              r['all']>entry['control']['all'] and r['forward']['late']>entry['control']['late'])
        if entry['release']:
            at=np.load(folder/sources[2]);st=np.load(strict/files[2])
            scale_t=1. if fam=='strict' else scales(at,tn)/scales(st,tn)
            xt=matrix('test',tn)
            pp=at+scale_t*(xt[:,columns(best)]@np.mean(preds[best]['weights'],axis=0))
            entry['test']=blend.serialize_submission(OUT/f'submission-conditional-{fam}.parquet',pp,testkeys,blend.TEMPLATE)
            for tag,v in [('oof',aa+scale_o*preds[best]['oof']),('temporal',ff+scale_f*preds[best]['temporal']),('test',pp)]:np.save(OUT/f'conditional-{fam}-{tag}.npy',v)
            del xt
        report['anchors'][fam]=entry
        for dest in (OUT/'conditional.json',Path(__file__).parent/'conditional.json'):dest.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':run()
