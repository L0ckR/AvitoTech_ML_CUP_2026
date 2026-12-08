"""Train-only evidence from the sequence of semantic topics in an unchanged display."""
from pathlib import Path
import numpy as np
import polars as pl
from ..common_menu_choice.data import WORK as MENU, BANK, OFFER, CHOICE, RAW_TRAIN, RAW_VAL, Codebook

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-topic-cadence')
WIDTH = 8
NODES = 3456

def aggregate(code, weights, n):
    return np.bincount(code, weights=weights, minlength=n).astype('f4')

def cadence(g, blocks, n, count):
    # Remove within each fixed 8-slot band the exact expected count under a uniform permutation.
    # Ignore code 0 only after aggregation. It identifies a missing topic and is retained as a slot.
    minlength = len(np.bincount(blocks))
    block_length = np.bincount(blocks,minlength=minlength)
    k, ix, m = np.unique(blocks * (n+1) + g, return_inverse=True, return_counts=True)
    b, code = np.divmod(k,n+1)
    length = block_length[b]
    output=[]
    for gap in [1,2]:
        observed=(g[gap:]==g[:-gap])&(blocks[gap:]==blocks[:-gap])
        actual=aggregate(g[gap:][observed],None,n)
        expectation = np.maximum(length-gap,0)*m*(m-1)/np.maximum(length*(length-1),1)
        expected=aggregate(code,expectation,n)
        output.append((actual-expected)/np.sqrt(np.maximum(count,1)))
    return np.asarray(output).T

def stage(train):
    part='train' if train else 'val'
    source=np.load(CHOICE/(part+'.npz'))
    data=np.load(MENU/(part+'.npz')); feed=data['feed']; sizes=data['size']
    source_feed=source['feed']; ids=np.searchsorted(source_feed,feed)
    assert np.array_equal(source_feed[ids],feed)
    if train:
        donor=pl.read_parquet(BANK/'donors.parquet').sort('doc')
        docs=np.searchsorted(donor['feed_id'].to_numpy(),feed)
        assert np.array_equal(donor['feed_id'].to_numpy()[docs],feed)
        offsets=np.fromfile(BANK/'offsets.bin',dtype='i8'); bank=np.memmap(BANK/'offers.bin',OFFER,'r')
        assert np.array_equal(np.diff(offsets)[docs],sizes)
    else:
        topic=data['topic']; itemoffset=np.r_[0,sizes.cumsum()]
    book=Codebook(RAW_TRAIN if train else RAW_VAL)
    hix=source['hist_idx'][ids]; hc=source['hcat'][ids]
    hs=book.nodes(hix.ravel(),hc.ravel()).reshape(hix.shape)
    kind=source['htype'][ids]; src=source['hsource'][ids]
    b=data['buyer']; center=book.book
    v1=b[:,:128] @ center.T
    v2=b[:,128:] @ center.T
    result={};rng=np.random.default_rng(7849601)
    for a in range(0,len(feed),4096):
        sl=slice(a,a+4096); size=sizes[sl];r=np.repeat(np.arange(len(size)),size)
        start=np.r_[0,size.cumsum()[:-1]];pos=np.arange(len(r))-start[r]
        if train:
            doc=docs[sl]; bb=bank[offsets[doc][r]+pos]
            assert np.array_equal(bb['doc'],doc[r])
            raw=bb['node']; flags=bb['flags']; prior=bb['expected']
        else:
            raw=topic[itemoffset[a]:itemoffset[min(a+4096,len(feed))]]
        key, group, cnt=np.unique(r*(NODES+1)+raw+1,return_inverse=True,return_counts=True)
        rr,t=np.divmod(key,NODES+1); t-=1
        good=t>=0;g=group+1;n=len(key)+1
        rows=rr+a; c=np.maximum(t,0)//64; sid=np.maximum(t,0)%64
        ct=np.bincount(rr*54+c,weights=cnt*good,minlength=len(size)*54)
        sct=np.bincount(rr*64+sid,weights=cnt*good,minlength=len(size)*64)
        same=hs[rows]==t[:,None];samec=hc[rows]==c[:,None];sames=(hs[rows]>=0)&((hs[rows]%64)==sid[:,None])
        mat=[c,sid,t,cnt,ct[rr*54+c],sct[rr*64+sid],size[rr],cnt/size[rr],cnt/np.maximum(ct[rr*54+c],1),v1[rows,sid],v2[rows,sid]]
        for hits in [same,samec,sames]:
            mat.extend([np.where(hits.any(1),hits.argmax(1),50),hits[:,:4].sum(1),hits[:,:12].sum(1),hits.sum(1)])
        for flag in [kind[rows]==1,src[rows]==1,src[rows]==0]:
            mat.append((same*flag).sum(1))
        chunk={'row':rows,'topic':t,'count':cnt,'x':np.column_stack(mat).astype('f4')}
        if train:
            block=np.cumsum(np.r_[True, (r[1:]!=r[:-1])|((pos[1:]%WIDTH)==0)])-1
            shuffle=np.lexsort((rng.random(len(g)),block))
            y=(flags>>1)&1; hold=flags&1
            def agg(w):return aggregate(g,w,n)[1:]
            def seq(values):
                z=cadence(values,block,n,np.bincount(values,minlength=n))[1:]
                return np.c_[z[:,0],z[:,1]-z[:,0]]
            chunk.update(real=seq(g),sham=seq(g[shuffle]),cross=seq(np.where(hold==0,g,0)),cross_sham=seq(np.where(hold[shuffle]==0,g[shuffle],0)),early=agg(1-(pos+.5)/size[r])/cnt,
                         prob=agg(prior*hold),positive=agg(y*hold),hcount=agg(hold),all_positive=agg(y),all_prob=agg(prior))
        for name,arr in chunk.items():result.setdefault(name,[]).append(arr[good])
    arrays={k:np.concatenate(v) for k,v in result.items()}
    np.savez(WORK/(part+'.npz'),**arrays);print(part, len(feed),len(arrays['row']),flush=True)

if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    stage(True);stage(False)
