"""Measure actual exposed-choice support by distinct buyers in both roles."""

import json
import numpy as np

from .dataset import CACHE, HERE
from ..implicit_action_als.supervised_coverage.measure import PRIOR, PUBLIC_CUTOFF, arrays


def support():
    load = lambda key: np.load(CACHE/(key+".npy"), mmap_mode="r")
    items = load("item")
    owner = load("uid")[load("ctx")].astype("i8")
    def roles(role):
        pairs = np.unique((load(role).astype("i8") << 32) | owner)
        ids, first, n = np.unique((pairs >> 32).astype("i4"),return_index=True,return_counts=True)
        cnt=np.zeros(len(items),"i4"); who=np.full(len(items),-1,"i8")
        idx=np.searchsorted(items,ids)
        cnt[idx] = n
        who[idx] = pairs[first] & 0xffffffff
        return cnt,who
    positive,first_p = roles("pos")
    negative,first_n = roles("neg")
    conditions = dict(
        observed=(positive+negative)>0,
        ever_positive=positive>=1,
        ever_negative=negative>=1,
        only_positive=(positive>=1)&(negative==0),
        only_negative=(negative>=1)&(positive==0),
        both_independent=(positive>=1)&(negative>=1)&((positive>1)|(negative>1)|(first_p!=first_n)),
        positive_two_negative_two=(positive>=2)&(negative>=2),
        positive_five_negative_five=(positive>=5)&(negative>=5),
    )
    def summarize(ii, y=None):
        ix = np.searchsorted(items,ii).clip(0,len(items)-1)
        seen = items[ix]==ii
        out=dict(rows=len(ii),positives=None if y is None else int(y.sum()),support={})
        for label,cond in conditions.items():
            flag=seen & cond[ix]
            record=dict(rows=int(flag.sum()), share=float(flag.mean()))
            if y is not None:
                record.update(positives=int(y[flag].sum()),fraction_positive=float(y[flag].sum()/y.sum()))
            out["support"][label]=record
        return out
    val={}
    with np.load(PRIOR) as z:
        ii,t,y=[z[k] for k in ("i","t","y")]
        for label,mask in [("early",(t>1790110848)&(t<=1790233728)),("late",t>1790233728)]:
            val[label]=summarize(ii[mask],y[mask])
    pub=[]
    for n in range(64):
        feeds=arrays("test",n,"timestamp")<=PUBLIC_CUTOFF
        pub.append(arrays("test",n,"iid")[np.repeat(feeds,arrays("test",n,"size"))])
    val["presumed_public"]=summarize(np.concatenate(pub))
    result=dict(item_counts={c:int(mask.sum()) for c,mask in conditions.items()},waves=val)
    path=HERE/"pair-support.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(result["item_counts"])
    for wave,r in val.items():
        print(wave,[(kind,record["rows"],record.get("positives")) for kind,record in r["support"].items()])
if __name__=="__main__":
    support()
