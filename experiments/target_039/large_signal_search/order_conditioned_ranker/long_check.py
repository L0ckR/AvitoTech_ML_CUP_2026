"""Freeze the signed shift and 120+ rule; check earlier, separate OOF buyers with refitted calibrations."""
import json
import numpy as np
import polars as pl
from .stage import WORK,HERE
from ..organic_choices.evaluate import baselines,CHOICE
from ..exact_covisits.recent.release import arrays
from ..cross_category_audience.evaluate import combine
from ..choice_expert.evaluate import components,calibration,ranked_metrics,FIT_END,TUNE_END,transfer,BINS

def main():
    raw,fit,anchor,_,_=baselines()
    f,i,y,t,u=[raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp','user_id']]
    st,size=components(f)
    cut=int(np.median(t[st][fit[st]]));held=fit&(t>cut)
    a=fit&(t<=cut)&(~np.isin(u,np.unique(u[held&(u>0)])))
    assert np.unique(f[a]).size>3000 and not np.intersect1d(u[a&(u>0)],u[held]).size
    p=pl.read_parquet(CHOICE/'validation-predictions-equal-42-666.parquet')
    assert p.select('feed_id','item_id','target').cast(raw.select('feed_id','item_id','target').schema).equals(raw.select('feed_id','item_id','target'))
    personal=p['direct'].to_numpy().astype(float)-p['intrinsic'].to_numpy().astype(float)
    k,old,new=arrays('val')
    assert k.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    choice,cw=calibration(anchor,personal,y,f,a,st,size)
    base,gw=combine(choice.astype(float),[old,new],y,a,f)
    z=np.load(WORK/'val-scores.npz');weights={};scores={'base':base}
    shifts={'real':z['real_random']-z['real_logged'],'shuffled':z['shuffled_random']-z['shuffled_logged'],
            'no_policy_switch':z['real_logged']-z['ordinary']}
    for arm,shift in shifts.items():
        scores[arm],weights[arm]=calibration(base.astype(float),shift,y,f,a,st,size)
    def inspect(values,mask):
        ff,ii,yy=f[mask],i[mask],y[mask];ss,nn=components(ff);valid=nn>=120
        nd={};top={}
        for arm,v in values.items():nd[arm],top[arm]=ranked_metrics(v[mask],ff,ii,yy)
        out=dict(feeds=len(nn),long_feeds=int(valid.sum()),scores={})
        for arm in ['real','shuffled','no_policy_switch']:
            dst=nd[arm]-nd['base'];yt=yy[top[arm]];yt0=yy[top['base']]
            out['scores'][arm]=dict(long_delta=float(dst[valid].mean()),full_population_if_long_only=float((dst*valid).mean()),
                  fixes=int((valid&(yt>0)&(yt0==0)).sum()),losses=int((valid&(yt==0)&(yt0>0)).sum()))
        out['real_vs_shuffled_long']=float(np.mean((nd['real']-nd['shuffled'])[valid]))
        return out
    r={'calibration_feeds':int(np.unique(f[a]).size),'earlier_strict_cut':cut,'choice_calibration':cw,'graph_calibration':gw,
                'contrast_weights':weights,'held_older_half':inspect(scores,held)}
    print(r,flush=True)
    (HERE/'long-check.json').write_text(json.dumps(r,indent=2)+'\n')

if __name__=='__main__':main()
