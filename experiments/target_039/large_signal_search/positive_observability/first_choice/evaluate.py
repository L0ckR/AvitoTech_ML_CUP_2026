"""Evaluate first-witness, topmost-positive and ordinary heads on identical untouched official candidates."""
import numpy as np
from .features import NC
from .train import ARMS
from .roster import WORK,write
from ..browsing_passes.next_choice.data import ARCHIVE
from ...target_guided_updates.evaluate import assess,compare,official_scorer


GRID=(0.,1/32,1/16,1/8,1/4,1/2,1.,2.)


def corrections(split,off):
    x=np.load(WORK/(split+'-features.npy'),mmap_mode='r');m=dict(np.load(WORK/'model.npz'))
    np.testing.assert_array_equal(m['names'],ARMS);assert x.shape==(off[-1],NC)
    pred=np.zeros((len(x),len(ARMS)),'f4');n=np.diff(off)
    for start in range(0,len(x),150000):
        s=slice(start,start+150000);v=np.clip((x[s]-m['center'][:NC])/m['scale'][:NC],-6,6)
        pred[s]=v@m['coef'][:NC]
    out={k:pred[:,j].astype('f8') for j,k in enumerate(ARMS)}
    for a,b in [('first','top'),('first','ordinary'),('shuffled','top'),('shuffled','ordinary'),('top','ordinary'),
                ('matched','ordinary'),('matched_strict','ordinary'),('first','matched_strict')]:
        out[a+'_minus_'+b]=out[a]-out[b]
    for k,v in out.items():out[k]=v-np.repeat(np.add.reduceat(v,off[:-1])/n,n)
    return out


def main():
    d=dict(np.load(ARCHIVE));off=d['off'];n=np.diff(off);g=np.repeat(np.arange(len(n)),n)
    z=corrections('val',off);f,i,b,y=(d[k] for k in ('f','i','b','y'))
    sets={p:np.flatnonzero(d[p][g]) for p in ('fit','cal','early','late')};judge=official_scorer()
    def score(p,k=None,a=0.,check=False):
        rr=sets[p];s=b[rr] if not a else (b[rr].astype('f8')+a*z[k][rr]).astype('f4')
        return assess(s,f[rr],i[rr],y[rr],judge if check else None)
    refs={p:score(p,check=True) for p in ('cal','early','late')}
    cal={k:[(score('cal',k,a)['ndcg']-refs['cal']['ndcg']).mean() if a else 0. for a in GRID] for k in z}
    dose={k:GRID[np.argmax(v)] for k,v in cal.items()}
    grouped=[('first','top'),('first','ordinary'),('first','matched'),('first','matched_strict'),('first','shuffled'),
             ('first_minus_top','shuffled_minus_top'),('first_minus_ordinary','shuffled_minus_ordinary'),
             ('first_minus_ordinary','matched_minus_ordinary'),('first_minus_ordinary','matched_strict_minus_ordinary'),
             ('first_minus_ordinary','top_minus_ordinary'),('top','ordinary'),('top','shuffled')]
    out=dict(public=.3727161009,grid=GRID,cal=cal,dose=dose,waves={},amplitude={})
    sr=n[d['fit']];r=sets['fit'];ptr=np.r_[0,sr.cumsum()]
    for k,s in z.items():out['amplitude'][k]=np.sqrt(np.mean(np.add.reduceat(s[r]**2,ptr[:-1])/sr))
    for p in ('early','late'):
        cache={};yy=y[sets[p]]
        def take(k,a):
            if not a:return refs[p]
            if (k,a) not in cache:cache[k,a]=score(p,k,a,a==dose[k] and k in ('first','top','first_minus_top','first_minus_ordinary'))
            return cache[k,a]
        res={'base':refs[p]['ndcg'].mean(),'groups':len(refs[p]['ndcg']),'arms':{},'comparisons':{}}
        for k in z:
            res['arms'][k]={}
            for tag,alpha in [('own',dose[k]),('unit',1.)]:
                q=take(k,alpha);res['arms'][k][tag]=dict(alpha=alpha,ndcg=q['ndcg'].mean(),**compare(q,refs[p],yy))
        for a,b0 in grouped:
            cp={}
            for tag,t,u in [('same_weight',dose[a],dose[a]),('own',dose[a],dose[b0]),('unit',1.,1.)]:
                cp[tag]=compare(take(a,t),take(b0,u),yy)
            res['comparisons'][a+'_versus_'+b0]=cp
        out['waves'][p]=res
    write('official',out)
    print('weights',dose)
    for p,v in out['waves'].items():print(p,{k:round(a['own']['delta'],7) for k,a in v['arms'].items()})
if __name__=='__main__':main()
