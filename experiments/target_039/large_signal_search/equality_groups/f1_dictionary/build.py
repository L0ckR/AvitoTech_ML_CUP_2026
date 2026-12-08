"""Build an f1-only dictionary with corroborating measurements and strict conflict vetoes."""
import json
import subprocess
import numpy as np
import polars as pl

from .replication import WORK,HERE,ROSTER,RAW_VAL,interior


def prepare():
    files=list(json.loads(ROSTER.read_text()).values())
    val=pl.read_parquet(str(RAW_VAL/"impressions/*.parquet"),columns=["user_id","timestamp"])
    vu=val["user_id"].filter(val["user_id"]>0).unique()
    first=(pl.scan_parquet(files).select("user_id","timestamp","feed_id").filter((pl.col("user_id")>0)&~pl.col("user_id").is_in(vu.implode()))
           .sort("timestamp","feed_id").unique("user_id",keep="first").collect())
    assert first["timestamp"].max()<val["timestamp"].min()
    keep=first["feed_id"]
    pairs=[]; bits=[]
    cells=[]; edge_n=0; entry_n=0
    with (WORK/"all-observations.bin").open("wb") as f:
        for file in files:
            df=(pl.read_parquet(file,columns=["feed_id","item_id","f1","category_id"]).filter(pl.col("feed_id").is_in(keep.implode()))
                .explode("item_id","f1","category_id").filter((pl.col("item_id")>0)&interior("f1")))
            vals=df["f1"].to_numpy().view("i4")
            np.column_stack((df["feed_id"].to_numpy(),df["item_id"].to_numpy(),vals)).astype("i4").tofile(f)
            entry_n+=len(df)
            groups=(df.group_by("feed_id","category_id","f1").agg(pl.col("item_id").unique().sort())
                    .with_columns(pl.col("item_id").list.len().alias("n")).filter(pl.col("n").is_between(2,12)))
            n=groups["n"].to_numpy().astype(int)
            ii=groups["item_id"].explode().to_numpy().astype(np.uint64)
            cell=np.repeat(np.arange(len(groups)),n)
            cells.append((ii.astype("i4"),cell.astype("i4")+edge_n))
            edge_n+=len(groups)
            value=groups["f1"].to_numpy().view("i4")
            for offset in range(1,12):
                mask=cell[:-offset]==cell[offset:]
                pairs.append((ii[:-offset][mask]<<np.uint64(32))|ii[offset:][mask])
                bits.append(value[cell[:-offset][mask]])
    key=np.concatenate(pairs); value=np.concatenate(bits)
    ix=np.argsort(key,kind="stable")
    key=key[ix];value=value[ix]
    start=np.r_[0,1+np.flatnonzero(np.diff(key))]
    count=np.diff(np.r_[start,len(key)])
    mx=np.maximum.reduceat(value,start);mn=np.minimum.reduceat(value,start)
    firstbits=key[start]
    eligible=(count>=2)&(mx!=mn)
    k=firstbits[eligible];cnt=count[eligible]
    a=(k>>np.uint64(32)).astype("i4"); b=k.astype("i4")
    ids=np.unique(np.r_[a,b])
    order=np.lexsort((b,a,-cnt))
    np.column_stack((np.searchsorted(ids,a[order]),np.searchsorted(ids,b[order]))).astype("i4").tofile(WORK/"edges.bin")
    raw=np.memmap(WORK/"all-observations.bin",mode="r",dtype="i4").reshape(-1,3)
    with (WORK/"core-observations.bin").open("wb") as ff:
        for left in range(0,len(raw),500000):
            feed,item,v=raw[left:left+500000].T
            loc=np.searchsorted(ids,item).clip(max=len(ids)-1)
            use=ids[loc]==item
            np.column_stack((loc[use],feed[use],v[use])).astype("i4").tofile(ff)
    np.save(WORK/"core-ids.npy",ids)
    np.savez(WORK/"cells.npz",item=np.concatenate([r[0] for r in cells]),cell=np.concatenate([r[1] for r in cells]))
    return dict(independent_buyers=len(first),all_interior_entries=entry_n,eligible_small_cells=edge_n,observed_pair_votes=len(key),
                unique_small_cell_edges=len(firstbits),confirmed_at_two_distinct_values=len(a),core_candidate_nodes=len(ids))


def main():
    WORK.mkdir(exist_ok=True)
    inventory=prepare()
    binary=WORK/"strict"
    subprocess.run(["c++","-std=c++17","-O3",str(HERE/"strict.cpp"),"-o",str(binary)],check=True)
    ids=np.load(WORK/"core-ids.npy")
    res=subprocess.run([str(binary),str(len(ids)),str(WORK/"core-observations.bin"),str(WORK/"edges.bin"),str(WORK/"strict-roots.bin")],
                       capture_output=True,text=True,check=True)
    roots=np.fromfile(WORK/"strict-roots.bin",dtype="i4")
    assert len(roots)==len(ids)
    _,g,sizes=np.unique(roots,return_inverse=True,return_counts=True)
    keep=sizes>=2
    labels=np.zeros(len(sizes),dtype="i4")
    labels[keep]=np.arange(1,keep.sum()+1,dtype="i4")
    core=labels[g]
    cids=ids[core>0];groups=core[core>0]
    np.savez(WORK/"core.npz",ids=cids,group=groups)
    # Extend only noncore listings. Do not create additional bridges between two core groups.
    with np.load(WORK/"cells.npz") as z: item=z["item"];cell=z["cell"]
    loc=np.searchsorted(cids,item).clip(max=len(cids)-1)
    lab=np.where(cids[loc]==item,groups[loc],0)
    st=np.r_[0,1+np.flatnonzero(np.diff(cell))]
    n=np.diff(np.r_[st,len(cell)])
    mx=np.maximum.reduceat(lab,st)
    mn=np.minimum.reduceat(np.where(lab>0,lab,2**31-1),st)
    count=np.add.reduceat((lab>0).astype("i4"),st)
    certain=(mx==mn)&(mx>0)
    use=(lab==0)&np.repeat(certain,n)
    # Count corroboration from distinct buyers, or from at least two already confirmed IDs in the one cell.
    vote=pl.DataFrame({"item":item[use],"g":np.repeat(mx,n)[use],"multi":np.repeat(count>=2,n)[use]})
    tally=(vote.group_by("item","g").agg(pl.len().alias("num"),pl.col("multi").sum().alias("multi"))
           .with_columns(pl.col("g").len().over("item").alias("groups")).filter((pl.col("groups")==1)&((pl.col("num")>=2)|(pl.col("multi")>=1))))
    out=pl.concat([pl.DataFrame({"item":cids,"g":groups,"core":np.ones(len(cids),bool)}),
        tally.select("item","g",pl.lit(False).alias("core"))]).sort("item")
    assert out["item"].n_unique()==len(out)
    np.savez(WORK/"dictionary.npz",ids=out["item"].to_numpy(),group=out["g"].to_numpy(),core=out["core"].to_numpy())
    inventory.update(dict(merges=res.stdout.strip(),n_groups=int(keep.sum()),core_ids=len(cids),total_ids=len(out),
                          largest_core_groups=np.sort(sizes[keep])[-12:][::-1].tolist(),extended_ids=len(tally),
                          largest_extended_groups=out.group_by("g").len().sort("len",descending=True)["len"].head(12).to_list()))
    (HERE/"build.json").write_text(json.dumps(inventory,indent=2)+"\n")
    print(inventory,flush=True)


if __name__=="__main__": main()
