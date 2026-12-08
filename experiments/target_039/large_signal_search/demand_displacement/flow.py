"""Calendar-local excess of a witnessed loss-to-entry direction above both market marginals and earlier routes."""
import numpy as np
from .data import WORK,ARCHIVE,BIN,write
from ..input_information.sequence_negatives.assess import hash64


LEVELS=('category','within_category')
PERIODS=('frozen2','rolling7')
COLS=('real','sham','stationary','marginal','count','available')
BASE=4096


def shuffle(source,level):
    a,b,t,dt,panel=(source[k] for k in ('a','b','t','gap','panel'))
    tier=np.searchsorted((3600,21600),dt)
    broad=a//64 if level=='within_category' else np.zeros(len(a),'i2')
    ix=np.lexsort((source['uid'],panel,broad,tier,t//BIN))
    g=np.stack((t[ix]//BIN,tier[ix],broad[ix],panel[ix]),axis=1)
    limits=np.r_[0,1+np.flatnonzero(np.any(g[1:]!=g[:-1],axis=1)),len(g)]
    rng=np.random.default_rng(790319);fake=b.copy()
    # An admissible degree-preserving switch never makes either route a self transition.
    for start,end in zip(limits[:-1],limits[1:]):
        pool=ix[start:end]
        if len(pool)<2:continue
        for _ in range(5):
            perm=rng.permutation(pool);last=len(pool)//2
            x,z=perm[:last],perm[last:2*last]
            ok=(a[x]!=fake[z])&(a[z]!=fake[x])
            aa,bb=x[ok],z[ok];fake[aa],fake[bb]=fake[bb].copy(),fake[aa].copy()
        np.testing.assert_array_equal(np.sort(fake[pool]),np.sort(b[pool]))
    assert (fake!=a).all()
    return fake


class Counts:
    def __init__(self,a,b,selection):
        a,b=a[selection].astype('i8'),b[selection].astype('i8')
        self.n=len(a);self.a=np.bincount(a,minlength=BASE);self.b=np.bincount(b,minlength=BASE)
        self.keys,self.val=np.unique(a*BASE+b,return_counts=True)
    def get(self,x):
        if not len(self.keys):return np.zeros(len(x))
        k=np.searchsorted(self.keys,x);k=k.clip(max=len(self.keys)-1)
        return np.where(self.keys[k]==x,self.val[k],0)


def score(bank,panel,query_time,a,b,period,lag=0):
    t=bank['t'];x=bank['a'];v=bank['b'];fake=bank['fake']
    last=(min(query_time-lag,int(t[panel].max())+1) if period=='frozen2' else query_time-lag)
    width=2*86400 if period=='frozen2' else 7*86400
    recent=panel&(t<last)&(t>=last-width);prior=panel&(t<last-width)
    aa=np.clip(a.astype('i8'),0,BASE-1);bb=np.clip(b.astype('i8'),0,BASE-1)
    key=aa*BASE+bb;legit=(a>=0)&(b>=0)&(a!=b)
    if bank['level']=='within_category':legit&=(a//64==b//64)
    shared=np.stack([Counts(x,v,recent&(bank['panel']==k)).get(key) for k in (0,1)])
    r=Counts(x,v,recent);l=Counts(x,v,prior)
    rr,old=r.get(key),l.get(key);coverage=legit&(rr>0)
    # During the held-source audit only one half may emit counts, so require two independent buyers.
    dual=(shared.min(0)>0) if np.unique(bank['panel'][panel]).size==2 else rr>=2
    support=legit&dual&(old>=1)
    features=np.zeros((len(a),len(COLS)),'f4')
    features[:,4]=np.where(coverage,rr,0);features[:,5]=support
    if not support.any() or l.n==0:return features
    # In-domain destination rates: within-category routes use a denominator local to the old category.
    if bank['level']=='within_category':
        ltotal=np.bincount(np.arange(BASE)//64,weights=l.b,minlength=64)[bb//64]
        rtotal=np.bincount(np.arange(BASE)//64,weights=r.b,minlength=64)[bb//64]
        cells=64
    else:ltotal,rtotal,cells=l.n,r.n,54
    bp=(l.b[bb]+.5)/(ltotal+cells*.5)
    br=(r.b[bb]+24*bp)/(rtotal+24)
    drift=br/bp
    for k,prior_count,recent_count in [(0,old,rr),(1,Counts(x,fake,prior).get(key),Counts(x,fake,recent).get(key))]:
        historical=(prior_count+16*bp)/(l.a[aa]+16)
        expected=historical*drift
        value=np.log((recent_count+16*expected)/((r.a[aa]+16)*expected))
        features[support,k]=np.clip(value[support],-3,3)
        if k==0:
            features[support,2]=np.clip(np.log(historical[support]/bp[support]),-4,4)
            features[support,3]=np.clip(np.log(drift[support]),-3,3)
    return features


def held_source(bank):
    fixed=bank['panel']==0;out={}
    # Match the genuine next theme against another held buyer's destination, preserving time,
    # snapshot duration, and broad within-category stratum. Neither was in the source count panel.
    held=(~fixed)&(bank['t']>=bank['t'].max()-4*86400)&(bank['b']!=bank['fake'])
    ids=np.flatnonzero(held);aa=bank['a'][ids];bb=np.column_stack((bank['b'][ids],bank['fake'][ids]))
    day=bank['t'][ids]//BIN*BIN
    for lag in (0,2*86400):
        feat=np.zeros((len(ids),2,len(COLS)),'f4')
        for t in np.unique(day):
            rows=np.flatnonzero(day==t);q=score(bank,fixed,t,np.repeat(aa[rows],2),bb[rows].ravel(),'frozen2',lag)
            feat[rows]=q.reshape(len(rows),2,len(COLS))
        row={}
        for selection,m in [('all',np.ones(len(ids),bool)),('both_supported',feat[:,:,5].all(1))]:
            record={}
            for j,tag in enumerate(COLS[:4]):
                diff=feat[m,0,j]-feat[m,1,j];record[tag]=dict(correct=int((diff>0).sum()),tied=int((diff==0).sum()),
                    incorrect=int((diff<0).sum()),accuracy=float(np.mean((diff>0)+.5*(diff==0))) if len(diff) else None)
            row[selection]=record
        out[str(lag)]=row
    return out


def main():
    d=np.load(ARCHIVE);org=np.load(WORK/'official.npz');offs=d['off'];n=np.diff(offs)
    g=np.repeat(np.arange(len(n),dtype='i4'),n);tt=d['t'][offs[:-1]]//BIN*BIN
    y=d['y']>0;out={};report={};fields={}
    for j,level in enumerate(LEVELS):
        bank=dict(np.load(WORK/(level+'.npz')));bank['level']=level;bank['fake']=shuffle(bank,level);panel=np.ones(len(bank['t']),bool)
        rep=dict(donors=len(panel),shuffled_changes=int((bank['fake']!=bank['b']).sum()),source=held_source(bank))
        late=bank['t'].max();rep['hours_between_last_completed_and_first_official']=(d['t'].min()-late)/3600
        assert np.all(d['t'].astype('i8')-late>=2*86400)
        aa=org['a'][g,j];bb=org['b'][:,j]
        for period in PERIODS:
            feat=np.zeros((len(g),len(COLS)),'f4')
            for t in np.unique(tt):
                rows=np.flatnonzero(tt[g]==t)
                feat[rows]=score(bank,panel,t,aa[rows],bb[rows],period)
            name=level+'_'+period;out[name]=feat;counts={}
            for phase in ('fit','cal','early','late'):
                sel=d[phase];mask=sel[g];supported=feat[:,5]>0;some=feat[:,4]>0
                counts[phase]=dict(feeds=int(sel.sum()),rows=int(mask.sum()),positives=int(y[mask].sum()),
                    any_previous_witness_rows=int((mask&some).sum()),any_previous_witness_pos=int((y&mask&some).sum()),
                    corroborated_rows=int((mask&supported).sum()),corroborated_positives=int((y&mask&supported).sum()),
                    corroborated_feeds=int((sel&np.maximum.reduceat(supported,offs[:-1])).sum()))
            rep[period]=counts
        report[level]=rep
    np.savez(WORK/'values.npz',**out);write('evidence',report)
    print({k:v['frozen2']['late'] for k,v in report.items()},flush=True)
if __name__=='__main__':main()
