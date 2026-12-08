"""Reconstruct choices from training histories with negatives from the same buyer's offered items."""
import hashlib
import json
from pathlib import Path
import numpy as np
import numba as nb
from ..dec04_native.panel import OUT as NATIVE
from ..dec04_signal.collaborative import roster
from ..dec04_signal.competition import load
from ..dec04_signal.semantic import bank

OUT=NATIVE.parent/'dec05_history_choice'
H=16
NEG=5
SEED=120505
ORIGINS=(0,4,12,26)

@nb.njit
def older(ho,h,start,hi,hidx,hcat,ht):
    ix=np.full(H,-1,np.int32);ids=np.full(H,-1,np.int32)
    cat=np.zeros(H,np.int8);et=np.zeros(H,np.int8);taken=0
    for p in range(start,min(h,start+72)):
        row=ho+p
        if hidx[row]<0 or hi[row]<=0 or hi[row] in ids[:taken]:continue
        ix[taken]=hidx[row];ids[taken]=hi[row];cat[taken]=hcat[row];et[taken]=ht[row]
        taken+=1
        if taken==H:break
    return ix,ids,cat,et,taken

@nb.njit
def build(ids,co,cn,ho,hn,ci,cidx,cc,cy,cp,hi,hidx,hcat,ht):
    np.random.seed(SEED)
    capacity=len(ids)*(len(ORIGINS)+1)
    hv=np.full((capacity,H),-1,np.int32);hc=np.zeros((capacity,H),np.int8);he=hc.copy()
    cv=np.zeros((capacity,NEG+1),np.int32)
    category=np.zeros(capacity,np.int8);kind=np.zeros(capacity,np.int8)
    feed=np.zeros(capacity,np.int32);filled=0
    for f in ids:
        cs=co[f];m=cn[f];hs=ho[f];h=hn[f]
        clicks=np.flatnonzero(cy[cs:cs+m])
        for branch in range(len(ORIGINS)+1):
            current=branch==len(ORIGINS)
            slot=-1000
            if current:
                if not len(clicks):continue
                q=cs+clicks[np.random.randint(len(clicks))]
                item,idx,c,slot=ci[q],cidx[q],cc[q],cp[q];first=0
            else:
                p=ORIGINS[branch]
                if p>=h:continue
                q=hs+p;item,idx,c=hi[q],hidx[q],hcat[q];first=p+1
            if idx<0 or item<=0:continue
            hvv,hid,hcc,hee,k=older(hs,h,first,hi,hidx,hcat,ht)
            if k<3 or item in hid:continue
            # The positive and negatives have the same category, and every negative was
            # in the real offer. Future events never appear in the model's history input.
            rows=np.empty(m,np.int32);penalty=np.empty(m,np.float32);j=0
            for z in range(m):
                r=cs+z
                if cidx[r]<0 or cc[r]!=c or ci[r]==item or ci[r] in hid:continue
                if current and cy[r]>0:continue
                rows[j]=r
                penalty[j]=np.random.random()+(abs(cp[r]-slot)*.05 if current else 0.)
                j+=1
            if j<NEG:continue
            nearest=np.argsort(penalty[:j])[:NEG]
            cv[filled,0]=idx
            for z in range(NEG):cv[filled,z+1]=cidx[rows[nearest[z]]]
            hv[filled]=hvv;hc[filled]=hcc;he[filled]=hee
            category[filled]=c;kind[filled]=current;feed[filled]=f;filled+=1
    return hv[:filled],hc[:filled],he[:filled],cv[:filled],category[:filled],kind[:filled],feed[:filled]


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    table,donors=roster()
    with np.load(NATIVE/'panel-density160.npz') as p:eligible=np.intersect1d(p['roster'][p['adapted']],donors)
    ids=np.sort(np.random.default_rng(SEED).choice(eligible,98304,replace=False))
    h,cat,event,choices,cc,kind,feed=build(ids,*[table[k].to_numpy() for k in ('cand_off','M','hist_off','H')],
        *[load('train',k) for k in ('cand_item_id','cand_emb_idx','cand_category_id','cand_target','cand_pos','hist_item_id','hist_emb_idx','hist_category_id','hist_event_type')])
    np.savez(OUT/'metadata.npz',cat=cat,event=event,category=cc,mode=kind,feed=feed,ids=ids,mask=h>=0)
    emb=bank('train')
    for key,rows in [('history',h),('choice',choices)]:
        path=OUT/f'{key}.tmp.npy'
        dst=np.lib.format.open_memmap(path,mode='w+',dtype='i1',shape=(*rows.shape,128))
        for lo in range(0,len(rows),4096):
            i=rows[lo:lo+4096]
            a=np.asarray(emb[np.maximum(i,0)])
            a[i<0]=0
            dst[lo:lo+len(i)]=a
        del dst
        path.replace(OUT/f'{key}.npy')
    report=dict(source_feeds=len(ids),source_fidx_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),
                history_choice=int((kind==0).sum()),click_choice=int((kind==1).sum()),within_category_negatives=NEG,
                recent_distinct_events=H,existing_source_pool='density160 intersect other-buyer last train histories')
    (OUT/'data.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)

if __name__=='__main__':main()
