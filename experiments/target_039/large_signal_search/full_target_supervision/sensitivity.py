"""Describe how the already fixed long-slate release gain varies across time and feeds."""
import json
import numpy as np
from .evaluate import HERE, WORK, frozen_context, canonical, mapped, order, comb, components, ranked_metrics, TUNE_END


def run():
    frame, ctx=frozen_context(WORK/'keys.parquet')
    f,i,base,anchor,personal,w,old,recent,cw,arc=ctx
    st,n=components(f)
    dist=np.mean([arc[k].astype(float) for k in [666,42,2026]],axis=0)
    common=np.load(canonical.OUT/'selected-2026.npz')['rank']
    def prediction(arm):
        s=[np.load(WORK/f'after-{arm}-{k}.npy') for k in (42,666)]+[common]
        return mapped(f,i,order(f,i,s),dist)
    addition=np.where(np.repeat(n>=120,n),prediction('large')-prediction('small'),0.)
    final=comb(anchor+addition,personal,w,f,old,recent,cw)
    y=frame['target'].to_numpy(); t=frame['timestamp'].to_numpy()[st]
    base_nd,_=ranked_metrics(base,f,i,y); new_nd,_=ranked_metrics(final,f,i,y)
    gains=new_nd-base_nd
    archive=json.loads((HERE/'results.json').read_text()); out={}
    for wave,mask in [('early',t<=TUNE_END),('late',t>TUNE_END)]:
        delta=gains[mask]
        assert abs(delta.mean()-archive[wave]['models']['after_increment']['delta'])<1e-12
        cut=np.unique(np.quantile(t[mask],[.25,.5,.75],method='lower'))
        period=np.searchsorted(cut,t[mask],side='left')
        order_abs=np.argsort(-abs(delta),kind='stable')
        card=dict(feeds=len(delta),improved=int((delta>1e-12).sum()),harmed=int((delta< -1e-12).sum()),
                  blocks=[dict(feeds=int((period==j).sum()),delta=float(delta[period==j].mean())) for j in range(len(cut)+1)],
                  delta_without_biggest_gain=float(np.delete(delta,np.argmax(delta)).mean()),
                  delta_without_5_largest_absolute_changes=float(np.delete(delta,order_abs[:5]).mean()),
                  largest_gain=float(delta.max()),largest_loss=float(delta.min()))
        out[wave]=card
    (HERE/'sensitivity.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)

if __name__=='__main__':run()
