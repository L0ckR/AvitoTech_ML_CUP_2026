"""Cross-check label construction and official validation control grouping before scoring."""
import numpy as np

from . import data, fit
from .. import evaluate as ev, train, seed_pool
from ..v9_stream.gru501.pre2_window.encoder import original


def run():
    target_fn = original()["targets"]
    plan = data.roster()
    rng = np.random.default_rng(42)
    compared = differing_heads = 0
    for part in list(plan["fit"])[::12]:
        source = train.load_shard("train",part)
        for index in plan["fit"][part][:4]:
            length = source.hlen[index]
            item, et, es = [a[index,:length][::-1] for a in (source.hid,source.htype,source.hsource)]
            # The materialized ID may exceed the upstream lookup-table integer range.
            _, local = np.unique(item,return_inverse=True)
            local = local.astype("i4")
            upstream = [np.full(length,-1,"i4") for _ in data.HEADS]
            target_fn(np.array([0,length]),local,et,es,*upstream)
            for prefix in rng.choice(np.arange(1,length),min(length-1,32),replace=False):
                chosen = data.future_positions(item,et,es,prefix)
                actual = [local[j] if j>=0 else -1 for j in chosen]
                np.testing.assert_array_equal(actual,[values[prefix-1] for values in upstream])
                compared += 1
                differing_heads += int(actual[0]!=actual[1])
    keys,off=seed_pool.canonical("val")
    metadata = np.concatenate([np.column_stack((s.feed,s.uid,np.minimum(s.hlen,data.WIDTH))) for s in
                              (train.Shard("val",p) for p in train.parts("val"))])
    metadata = metadata[np.argsort(metadata[:,0])]
    np.testing.assert_array_equal(metadata[:,0],keys["feed_id"].to_numpy()[off[:-1]])
    with np.load(ev.DATA) as labels:
        groups = np.select([labels[w] for w in ("cal","early","late")],[1,2,3],default=0)
    checks={}
    for group in np.unique(groups):
        ids=np.flatnonzero(groups==group)
        uid,length=metadata[ids,1],metadata[ids,2]
        donor=fit.matched_queries(length,uid)
        if ((uid!=0)&(uid[donor]==uid)).any():
            raise ValueError("The shuffled control uses a buyer's own history")
        checks[str(group)]=len(ids)
    ev.write_report(data.HERE/"audit.json",dict(verified_upstream_prefix_targets=compared,heads_different=differing_heads,
                    shuffle_fixed_points=0,shuffle_buyer_conflicts=0,shuffle_per_group=checks))
    print(compared,differing_heads,checks,flush=True)


if __name__=="__main__":
    run()
