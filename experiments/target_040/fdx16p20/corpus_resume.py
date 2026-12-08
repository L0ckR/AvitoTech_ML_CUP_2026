"""Finish the published content table and window corpora without holding a full window in RAM."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numba as nb
import numpy as np
from avito_ranker.features.trajectory_encoder import corpus as native
from avito_ranker.features.trajectory_encoder.files import content_files, corpus_dir
from avito_ranker.paths import root
from .storage import digest, publish_file


def open_array(stack,file,shape,dtype):
    stream = stack.enter_context(file.open("wb",buffering=256<<10))
    np.lib.format.write_array_header_1_0(stream,dict(descr=np.dtype(dtype).str,fortran_order=False,shape=tuple(shape)))
    return stream


def append(stream,values):
    buf = memoryview(np.ascontiguousarray(values)).cast("B")
    for start in range(0,len(buf),128<<10):
        stream.write(buf[start:start+(128<<10)])


def inspect_array(file):
    a = np.load(file,mmap_mode="r")
    if file.stat().st_size != a.offset+a.nbytes:
        raise IOError(f"Incomplete corpus output {file}")
    return a


def publish(file,target):
    a = inspect_array(file)
    if not target.exists():
        publish_file(file,target)
        return
    b = inspect_array(target)
    if a.shape != b.shape or a.dtype != b.dtype or any(not np.array_equal(a[lo:lo+65536],b[lo:lo+65536])
                                                     for lo in range(0,len(a),65536)):
        raise ValueError(f"Existing corpus output differs: {target}")


def finish_window_targets(folder,block_feeds=8192):
    """Resume a window whose tokens were committed before publication of its derived targets."""
    required=("seq_off","seq_split","tok_item","tok_et","tok_es","tok_cat","tgt_fe","tgt_new","window_feeds")
    if not all((folder/(k+".npy")).is_file() for k in required):
        return False
    off,labels,item,et,es,cat,stored_fe,stored_new,_=[inspect_array(folder/(k+".npy")) for k in required]
    if off[0]!=0 or len(labels)+1!=len(off) or any(len(a)!=off[-1] for a in (item,et,es,cat,stored_fe,stored_new)):
        raise ValueError(f"Misaligned stored window {folder}")
    pending=root()/"corpus-staging"/folder.name
    pending.mkdir(parents=True,exist_ok=True)
    receipt=pending/"ready.json"
    names=("tgt_fe_multi","item_cnt","item_cnt_fe","item_cnt_new")
    stamps=[(folder/(k+".npy")).stat().st_mtime_ns for k in required]
    if not receipt.exists():
        n_items=len(inspect_array(content_files("partial")[1]))
        counts=tuple(np.zeros(n_items,np.int32) for _ in range(3))
        with ExitStack() as stack:
            out=open_array(stack,pending/"tgt_fe_multi.npy",(int(off[-1]),native.N_FEED_OPEN_TARGETS),np.int32)
            for start in range(0,len(labels),block_feeds):
                stop=min(start+block_feeds,len(labels))
                a,b=off[start],off[stop]
                src=(off[start:stop+1]-a,item[a:b],et[a:b],es[a:b])
                fe,new=np.empty(b-a,np.int32),np.empty(b-a,np.int32)
                multi=np.empty((b-a,native.N_FEED_OPEN_TARGETS),np.int32)
                native.next_item_targets(*src,fe,new)
                native.next_feed_opens(*src,multi)
                if not np.array_equal(fe,stored_fe[a:b]) or not np.array_equal(new,stored_new[a:b]):
                    raise ValueError(f"Window target mismatch at sequences {start} to {stop}")
                count_rows(src[1],fe,new,counts)
                append(out,multi)
        for name,array in zip(names[1:],counts,strict=True):
            np.save(pending/(name+".npy"),array)
        hashes={name:digest(pending/(name+".npy")) for name in names}
        tmp=receipt.with_suffix(".pending")
        tmp.write_text(json.dumps(dict(source=stamps,hashes=hashes))+"\n")
        tmp.replace(receipt)
    record=json.loads(receipt.read_text())
    if record["source"]!=stamps:
        raise ValueError("Window inputs changed since target construction")
    for key in names:
        target=folder/(key+".npy")
        if not target.exists():
            staged=pending/(key+".npy")
            if digest(staged)!=record["hashes"][key]:
                raise ValueError(f"Invalid staged window target {staged}")
            publish(staged,target)
        if digest(target)!=record["hashes"][key]:
            raise ValueError(f"Invalid published window target {target}")
    print("Verified every stored feed-open and new-item target",folder.name,int(off[-1]),flush=True)
    return True


def full_table(partial,has,embeddings,candidates,emb_idx,out,out_mask,tmp,chunk=262144):
    # The native kernel chooses the first eligible embedding, keeping existing rows unchanged.
    first = np.full(len(has),-1,np.int64)
    seen = has.copy()
    for lo in range(0,len(candidates),1_000_000):
        native._first_embedding_row(candidates[lo:lo+1_000_000],emb_idx[lo:lo+1_000_000],seen,first)
    new = np.flatnonzero(seen & ~has)
    order = np.argsort(first[new])
    shape = (len(new),partial.shape[1])
    if shape[0]*shape[1] > 3*(1<<30):
        packed = np.lib.format.open_memmap(tmp/"new-rows.npy",mode="w+",dtype=np.int8,shape=shape)
    else:
        packed = np.empty(shape,dtype=np.int8)
    for lo in range(0,len(new),chunk):
        slots = order[lo:lo+chunk]
        packed[slots] = embeddings[first[new[slots]]]
    del first,order
    with ExitStack() as stack:
        writer = open_array(stack,out,partial.shape,partial.dtype)
        for start in range(0,len(has),chunk):
            stop = min(start+chunk,len(has))
            l,r = np.searchsorted(new,(start,stop))
            block = np.array(partial[start:stop])
            block[new[l:r]-start] = packed[l:r]
            append(writer,block)
    np.save(out_mask,seen)
    return len(new)


def complete_content():
    partial,mask = content_files("partial")
    full,full_mask = content_files("full")
    if full.is_file() and full_mask.is_file():
        a,b = inspect_array(full),inspect_array(full_mask)
        if a.shape!=inspect_array(partial).shape or b.shape!=inspect_array(mask).shape:
            raise ValueError("Full content table and mask have unexpected shapes")
        return
    with TemporaryDirectory(dir=root()) as output, TemporaryDirectory(dir=root()) as scratch:
        folder = Path(output)
        n = full_table(inspect_array(partial),inspect_array(mask),native.read_item_embeddings("train"),
                       native.read_flat("train","cand_item_id"),native.read_flat("train","cand_emb_idx"),
                       folder/full.name,folder/full_mask.name,Path(scratch))
        publish(folder/full.name,full)
        publish(folder/full_mask.name,full_mask)
        print(f"Full content table published, {n:,} new items",flush=True)


@nb.njit(cache=True)
def count_rows(items,fe,new,counts):
    for i in range(len(items)):
        counts[0][items[i]] += 1
        if fe[i]>=0:
            counts[1][fe[i]] += 1
        if new[i]>=0:
            counts[2][new[i]] += 1


def write_sequences(out,groups,n_items,overwrite,block_feeds=8192):
    lengths = np.concatenate([g[3] for g in groups])
    offsets = np.r_[0,lengths.cumsum()].astype(np.int64)
    codes = np.repeat([g[0] for g in groups],[len(g[3]) for g in groups]).astype(np.int8)
    n_tokens = int(offsets[-1])
    out.mkdir(parents=True,exist_ok=True)
    counts = tuple(np.zeros(n_items,np.int32) for _ in range(3))
    count_names = ("item_cnt","item_cnt_fe","item_cnt_new")
    with TemporaryDirectory(dir=root()) as name:
        folder = Path(name)
        with ExitStack() as stack:
            streams = {k:open_array(stack,folder/(k+".npy"),(n_tokens,),groups[0][1][field].dtype)
                       for field,k in native.TOKEN_FIELDS.items()}
            for key in ("tgt_fe","tgt_new","tgt_fe_multi"):
                shape = (n_tokens,native.N_FEED_OPEN_TARGETS) if key=="tgt_fe_multi" else (n_tokens,)
                streams[key] = open_array(stack,folder/(key+".npy"),shape,np.int32)
            for _,history,hist_off,H in groups:
                for lo in range(0,len(H),block_feeds):
                    spans = H[lo:lo+block_feeds]
                    off = np.r_[0,spans.cumsum()].astype(np.int64)
                    n = int(off[-1])
                    batch = {}
                    for field,key in native.TOKEN_FIELDS.items():
                        arr = np.empty(n,dtype=history[field].dtype)
                        native.reverse_gather(hist_off[lo:lo+block_feeds],spans,history[field],off[:-1],arr)
                        batch[key] = arr
                    fe,new = (np.empty(n,dtype=np.int32) for _ in range(2))
                    multi = np.empty((n,native.N_FEED_OPEN_TARGETS),np.int32)
                    inputs = (off,batch["tok_item"],batch["tok_et"],batch["tok_es"])
                    native.next_item_targets(*inputs,fe,new)
                    native.next_feed_opens(*inputs,multi)
                    count_rows(batch["tok_item"],fe,new,counts)
                    batch.update(tgt_fe=fe,tgt_new=new,tgt_fe_multi=multi)
                    for key,a in batch.items():
                        append(streams[key],a)
        for key,array in (("seq_off",offsets),("seq_split",codes),*zip(count_names,counts,strict=True)):
            np.save(folder/(key+".npy"),array)
        for key in ("seq_off","seq_split",*streams,*count_names):
            publish(folder/(key+".npy"),out/(key+".npy"))
    return {"seq_off":offsets}


def verify_fixture():
    rng = np.random.default_rng(7003)
    vocab = 50
    H = rng.integers(1,25,54,dtype=np.int64)
    off = native.feed_offsets(H)
    history = {k:rng.integers(1, vocab if k=="item_id" else 7,H.sum(),
                               dtype=np.int32 if k=="item_id" else np.int8) for k in native.TOKEN_FIELDS}
    ids = rng.permutation(len(H))
    groups = [(s,history,off[g],H[g]) for s,g in enumerate(np.array_split(ids,2))]
    with TemporaryDirectory() as temp:
        base = Path(temp)
        official,local = base/"official",base/"local"
        native._write_sequences(official,groups,vocab,False)
        write_sequences(local,groups,vocab,False,block_feeds=5)
        for f in official.glob("*.npy"):
            np.testing.assert_array_equal(np.load(f),np.load(local/f.name))
        interrupted=base/"interrupted"
        interrupted.mkdir()
        missing=("tgt_fe_multi","item_cnt","item_cnt_fe","item_cnt_new")
        for f in local.glob("*.npy"):
            if f.stem not in missing:
                (interrupted/f.name).hardlink_to(f)
        np.save(interrupted/"window_feeds.npy",ids)
        module=sys.modules[__name__]
        with patch.object(module,"root",lambda:base),patch.object(module,"content_files",lambda _k:(None,official/"item_cnt.npy")):
            assert finish_window_targets(interrupted,block_feeds=4)
        for name in missing:
            np.testing.assert_array_equal(np.load(interrupted/(name+".npy")),np.load(official/(name+".npy")))
        has = rng.random(vocab)>.65
        partial = rng.integers(-127,128,(vocab,128),dtype=np.int8)
        partial[~has] = 0
        candidates = rng.integers(vocab,size=3*vocab,dtype=np.int32)
        emb_idx = rng.integers(-1,vocab,size=len(candidates),dtype=np.int32)
        embeddings = rng.integers(-127,128,(vocab,128),dtype=np.int8)
        with patch.object(native,"read_item_embeddings",lambda _split:embeddings),patch.object(native,"read_flat",
                lambda _s,k,**_kw:candidates if k=="cand_item_id" else emb_idx):
            original = partial.copy()
            original_mask = native.add_train_candidates(original,has)
        full = base/"full.npy"
        mask = base/"mask.npy"
        full_table(partial,has,embeddings,candidates,emb_idx,full,mask,base,chunk=7)
        np.testing.assert_array_equal(original,np.load(full))
        np.testing.assert_array_equal(original_mask,np.load(mask))
        return dict(window_arrays=len(list(official.glob("*.npy"))),sequences=len(H),events=int(H.sum()),full_table_items=vocab,
                    window_arrays_exact=True,recovered_window_arrays_exact=len(missing),content_and_mask_exact=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stages",nargs="+",choices=("verify","full","window1","window2","window3"))
    stages=p.parse_args().stages
    for stage in stages:
        if stage=="verify":
            result = verify_fixture()
            Path(__file__).with_name("corpus-stream-check.json").write_text(json.dumps(result,indent=2)+"\n")
            print(result,flush=True)
        elif stage=="full":
            complete_content()
        else:
            window = int(stage[-1])
            directory = corpus_dir(stage)
            last = directory/"item_cnt_new.npy"
            if last.exists():
                inspect_array(last)
                continue
            if finish_window_targets(directory):
                continue
            existing = native.read_flat
            with patch.object(native,"_write_sequences",write_sequences),patch.object(native,"read_flat",
                    lambda split,key,**_kw:existing(split,key,mmap=True)):
                print(native.build_window_corpus(window),flush=True)
