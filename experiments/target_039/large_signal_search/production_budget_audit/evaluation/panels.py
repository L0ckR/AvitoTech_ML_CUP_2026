"""Test real panel resampling at the original eight-shard input budget."""
import json
import numpy as np
from .score import HERE, inputs, load, panel_choice, map_to_archive, assess, compare, official_scorer


def main():
    f,i,y,b,archive,masks=inputs()
    native=load('native',len(f))
    panels=[load('panel'+str(k),len(f)) for k in range(8)]
    np.testing.assert_array_equal(panels[0],load('real8',len(f)))
    avg=np.mean(panels,axis=0,dtype='f8')
    distinct_panels=np.mean(panels[1:],axis=0,dtype='f8')
    sources={**{f'panel{k}':panel for k,panel in enumerate(panels)},'merged64':load('real64',len(f)),
             'panel_mean':avg,'panel_probability':panel_choice(panels,f,native),'fresh_seven_mean':distinct_panels}
    judge=official_scorer()
    results={}
    for wave,use in masks.items():
        yy,ii,ff,prior,base=[a[use] for a in (y,i,f,archive,b)]
        delta=lambda raw: (prior.astype('f8')+(raw[use].astype('f8')-native[use])).astype('f4')
        def replace(raw):
            mapped=map_to_archive(delta(raw),prior,ff,ii)
            return (base.astype('f8')+(mapped.astype('f8')-prior)/3.).astype('f4')
        np.testing.assert_array_equal(replace(native),base)
        pub=assess(base,ff,ii,yy,judge)
        out={name:assess(replace(scores),ff,ii,yy,judge) for name,scores in sources.items()}
        table={k:compare(stats,pub,yy) for k,stats in out.items()}
        nd=np.stack([out['panel'+str(k)]['ndcg'] for k in range(8)])
        results[wave]=dict(to_incumbent=table,bag_to_merged=compare(out['panel_mean'],out['merged64'],yy),
                           choice_to_mean=compare(out['panel_probability'],out['panel_mean'],yy),
                           mean_over_eight_public_deltas=float((nd-pub['ndcg']).mean()),
                           per_feed_oracle_max_gain_over_eight_panels_and_base=float((np.maximum(nd.max(0),pub['ndcg'])-pub['ndcg']).mean()))
        print(wave,{k:round(v['delta'],7) for k,v in table.items()},flush=True)
    (HERE/'panel64.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
