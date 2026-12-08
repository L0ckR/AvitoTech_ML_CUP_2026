import json
from pathlib import Path
import numpy as np
from .. import data

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-sequence-choice-scale')
ARMS=('wide_full','wide_equal','strict_repeated')


def write(name,value):
    (HERE/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    info=data.source(near=False,work=WORK,fit_only=True)
    f=np.load(WORK/'fit.npz');n=len(f['uid']);old=np.load(data.WORK/'fit.npz');count=len(old['uid'])
    held=np.load(data.WORK/'hold.npz')['uid']
    assert not np.intersect1d(f['uid'],held).size and len(np.unique(f['uid']))==n
    ids=np.sort(np.random.default_rng(821217).choice(n,count,replace=False))
    np.save(WORK/'wide-equal-rows.npy',ids)
    info['equal']={'rows':len(ids),'overlap_narrow_buyers':len(np.intersect1d(f['uid'][ids],old['uid']))}
    info['wide_to_narrow']={'buyer_overlap':len(np.intersect1d(f['uid'],old['uid'])),'wide_cases':n,
                           'common_menu_and_positive':len(np.intersect1d(f['feed'].astype('i8')*2**32+f['items'][:,0],old['feed'].astype('i8')*2**32+old['items'][:,0]))}
    info['updates']={'wide_full':6*((n+255)//256),'wide_equal':6*((count+255)//256),'strict_repeated':6*((n+255)//256)}
    write('source',info);print(info,flush=True)
