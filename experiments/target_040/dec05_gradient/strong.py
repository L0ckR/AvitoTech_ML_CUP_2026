"""Forward early selection of fixed blend weights on the strict E125/co-vis source control."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import verify, blend
from .select import OUT

WEIGHTS = (0., .03125, .0625, .125, .25, .5)
NAMES = ('uniform','density','align','joint')


def main(forward_only):
    table,g,keys=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,g,keys)
    y=labels['target'].to_numpy()
    m=blend.wave_masks(table)
    masks={key:m[key] for key in ('all','early','late')}
    n=table['M'].to_numpy();users,feeds=table['user_id'].to_numpy(),table['feed_id'].to_numpy()
    test,_,tk=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
    tn=test['M'].to_numpy()
    anchor=OUT.parent/'dec04_streams'
    base={mode:normalize(np.load(anchor/f'control-covis-source-{mode}.npy'),size)
          for mode,size in [('oof',n),('temporal',n),('test',tn)]}
    def official(v,ms):
        return scores.official_report(labels,v,table,g,ms)[0]
    def per(v,mask):
        return scores.pack(v,y,table,mask)
    temporal={name:np.load(OUT/f'{name+("-full" if name in ("align","joint") else "")}-val.npy') for name in NAMES}
    fbase=per(base['temporal'],m['late'])
    obase=per(base['oof'],m['all'])
    report={'anchor':'dec04_streams/control-covis-source','fit':'weight per variant chosen on 2069 forward early slates',
            'forward_anchor':official(base['temporal'],{'early':m['early'],'late':m['late']}),
            'oof_anchor':official(base['oof'],masks),'arms':{}}
    for arm in NAMES:
        e=m['early'][g]
        ne=n[m['early']].astype('i8')
        from avito_ranker.metrics import ndcg_per_feed
        z1,z2=base['temporal'][e],temporal[arm][e]
        curve={w:float(ndcg_per_feed((1-w)*z1+w*z2,y[e],ne.cumsum()-ne,ne).mean()) for w in WEIGHTS}
        w=max(curve,key=curve.get)
        fw=(1-w)*base['temporal']+w*temporal[arm]
        p=per(fw,m['late'])
        entry={'early_grid':curve,'early_selected_weight':w,'forward':official(fw,{'early':m['early'],'late':m['late']}),
               'late_delta':blend.pair(p,fbase,users[m['late']],feeds[m['late']])}
        if not forward_only:
            v=(1-w)*base['oof']+w*np.load(OUT/f'{arm}-oof-val.npy')
            p=per(v,m['all'])
            entry['oof']=official(v,masks)
            entry['oof_delta_all']=blend.pair(p,obase,users,feeds)
            if w>0:
                t=(1-w)*base['test']+w*np.load(OUT/f'{arm}-test.npy')
                entry['test']=blend.serialize_submission(OUT/f'submission-covis-{arm}.parquet',t,tk,blend.TEMPLATE)
        report['arms'][arm]=entry
        print(arm,'weight',w,'forward_late',entry['forward']['late'],flush=True)
    name='strong-forward.json' if forward_only else 'strong.json'
    for dest in (OUT/name,Path(__file__).parent/name):
        dest.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--forward-only',action='store_true')
    main(p.parse_args().forward_only)
