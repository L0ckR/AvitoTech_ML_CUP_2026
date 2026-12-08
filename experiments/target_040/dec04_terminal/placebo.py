"""Check whether physically matched positions help beyond a shuffled within-slate position treatment."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ..fdx_pilot import blend, verify
from ..dec04_exposure import fit
from ..dec04_stack import scores
from .run import D,matches,source,train,z

def main():
    x,info,d,_=source()
    rng=np.random.default_rng(11634)
    p=d['pos'].copy()
    for lo,n in zip(d['starts'],d['sizes'],strict=True):rng.shuffle(p[lo:lo+n])
    d['pos']=p;f=d['rows'];delta=d['mx'][f]-p;short=d['mx'][f]<30
    d['delta']=delta;d['term']=(short&(delta==2))|(~short&(delta==0))|((d['mx'][f]==30)&(delta==2))
    d['suffix']=short&(delta<2)
    sets,_,_=matches(d)
    m=train(x,d['y'],d,sets['hybrid'],np.ones(len(sets['hybrid']),bool),info['features'])
    del x,sets,d
    ref=json.loads((D/'results.json').read_text())
    steps,arm,w=ref['selected']
    if arm!='hybrid':raise ValueError('This placebo is for the issued hybrid risk sets')
    vx,vi,_=fit.matrix('val');vx=fit.prepare_x(vx,vi)
    t,r,k=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),t,r,k)
    y=labels['target'].to_numpy();masks=blend.wave_masks(t)
    true=np.load(D/'terminal-val.npy')
    base=z(np.load(fit.OUT/'corrected-val.npy'),t,r)
    pseudo=(1-w)*base+w*z(m.predict(vx,num_iteration=steps,num_threads=3).astype('f'),t,r)
    vals={}
    for key,p in [('shuffled_positions',pseudo),('actual_positions',true)]:
        vals[key],sig=scores.official_report(labels,p,t,r,masks)
    a=scores.pack(true,y,t,masks['all']);b=scores.pack(pseudo,y,t,masks['all'])
    pairs={name:blend.pair(a[mask],b[mask],t['user_id'].to_numpy()[mask],t['feed_id'].to_numpy()[mask])
           for name,mask in masks.items()}
    report=dict(control='Within-slate uniform permutation of numeric pos before risk-set generation.',fixed_recipe=ref['selected'],
                seed=11634,waves=vals,paired_actual_minus_shuffled=pairs,scorer=sig)
    for path in [D/'placebo.json',Path(__file__).parent/'placebo.json']:path.write_text(json.dumps(report,indent=2)+'\n')
    print(vals,flush=True)

if __name__=='__main__':main()
