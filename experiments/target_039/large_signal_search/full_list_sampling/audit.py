"""Compare the realized sampled pair gradient with all negatives of the identical observed positive."""
import json
import numpy as np
import polars as pl
from scipy.special import expit
from .data import WORK,HERE
from ..witness_choice.learn import WORK as WITNESS
from ..choice_expert.evaluate import components


def main():
    columns=["q","feed_id","item_id","pos","target","cos",*[f"percent_f{j}" for j in range(1,6)],"percent_cos"]
    d=pl.read_parquet(WITNESS/"production/rows.parquet",columns=columns).sort("q","pos")
    meta=[]
    audit_ids=d["feed_id"].unique().to_numpy()
    for part in ("old","added"):
        with np.load(WORK/(part+".npz")) as z:
            keep=z["valid"]&np.isin(z["feed"],audit_ids)
            meta.append(pl.DataFrame({"feed_id":z["feed"][keep],"slots":z["sampled_slot"][keep].tolist()}))
    allmeta=pl.concat(meta)
    roster=(d.group_by("q").agg(pl.col("feed_id").first(),pl.len().alias("size"),pl.col("pos").n_unique().alias("positions"))
            .filter(pl.col("size")==pl.col("positions").cast(pl.UInt32))
            .join(allmeta,on="feed_id",how="inner",validate="1:1").sort("q"))
    d=d.join(roster.select("q"),on="q",how="semi",maintain_order="left")
    q=d["q"].to_numpy(); pos=d["pos"].to_numpy(); label=d["target"].to_numpy()
    st,n=components(q); assert np.array_equal(q[st],roster["q"].to_numpy())
    slot=np.asarray(roster["slots"].to_list(),dtype="i4"); avail=slot>=0
    # Search on a combined feed and slot key. Duplicate positions were excluded above.
    stride=1+int(pos.max());key=q.astype("i8")*stride+pos
    ix=np.searchsorted(key,q[st,None].astype("i8")*stride+slot).clip(0,len(q)-1)
    assert np.all(pos[ix[avail]]==slot[avail]) and np.all(label[ix[:,0]]==1)
    assert np.all(label[ix[:,1:][avail[:,1:]]]==0)
    row=np.repeat(np.arange(len(n)),n)
    maximum=np.maximum.reduceat(pos,st).astype(float)
    tail=maximum[row]-pos
    phi=np.column_stack((d.select(*columns[5:]).to_numpy(),np.log1p(pos),np.log1p(tail),tail==0))
    phi=np.nan_to_num(phi)
    phi=(phi-phi.mean(0))/phi.std(0).clip(.05)
    # Fixed, untuned linear scorer with both relevance and training-only position signals.
    coeff=np.array([.32,.12,.16,.12,.07,.05,.23,-.28,-.12,.15])
    s=phi@coeff
    diff=phi-phi[ix[row,0]]
    grad=expit(s-s[ix[row,0]])[:,None]*diff
    neg=np.add.reduceat(1-label.astype("i4"),st)
    target=np.add.reduceat(grad*(1-label[:,None]),st)/neg[:,None]
    sel=avail[:,1:].sum(1); near=np.minimum(3,neg)
    assert np.array_equal(sel,np.minimum(7,neg))
    weight=np.where(np.arange(7)<3,1/neg[:,None],(neg-near)[:,None]/(neg*np.maximum(1,sel-near))[:,None])*avail[:,1:]
    assert np.allclose(weight.sum(1),1)
    naive=(grad[ix[:,1:]]*avail[:,1:,None]).sum(1)/sel[:,None]
    corrected=(grad[ix[:,1:]]*weight[:,:,None]).sum(1)
    out={}
    for name,mask in [("all",n>0),("short",n<=50),("middle",(n>50)&(n<120)),("long",n>=120),
                      ("even_ids",roster["feed_id"].to_numpy()%2==0),("odd_ids",roster["feed_id"].to_numpy()%2!=0)]:
        base=target[mask].mean(0)
        def check(x):
            mean=x[mask].mean(0)
            return dict(relative_gradient_error=float(np.linalg.norm(mean-base)/np.linalg.norm(base)),
                        cosine=float(mean@base/(np.linalg.norm(mean)*np.linalg.norm(base))),
                        mean_per_feed_squared_error=float(np.mean(np.sum((x[mask]-target[mask])**2,axis=1))))
        out[name]=dict(feeds=int(mask.sum()),all_negative_pairs=int(neg[mask].sum()),naive=check(naive),importance=check(corrected))
    (HERE/"audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out["all"],flush=True)


if __name__=="__main__":
    main()
