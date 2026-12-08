"""Four genuinely offered alternatives, with equal opportunity count and mean display position for two topics."""
import json
from pathlib import Path
import subprocess
import numpy as np
import polars as pl
from ..conditional_audience.data import WORK as SOURCE
from ..episode_return.train import Codebook,TRAIN
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-balanced-topic-trials')
REC=np.dtype([('doc','i4'),('item','i4'),('node','i4'),('pos','i2'),('y','i2')])
def main():
    WORK.mkdir(exist_ok=True);book=Codebook(TRAIN);files=sorted((SOURCE/'parts').glob('*.parquet'));assert len(files)==512
    with (WORK/'rows.bin').open('wb') as fp:
        for j,path in enumerate(files):
            d=pl.read_parquet(path).sort('doc','pos');arr=np.empty(len(d),REC)
            for k in ('doc','item','pos','y'):arr[k]=d[{'item':'item_id','y':'target'}.get(k,k)]
            arr['node']=book.nodes(d['item_id__embedding_idx'].to_numpy(),d['category_id'].to_numpy());arr.tofile(fp)
            if (j+1)%128==0:print('topics',j+1,flush=True)
    np.save(WORK/'sid.npy',book.cache)
    finish()

def finish():
    subprocess.run(['g++','-O3','-std=c++17','-o',str(WORK/'quartets'),str(HERE/'quartets.cpp')],check=True)
    subprocess.run([str(WORK/'quartets'),str(WORK/'rows.bin'),str(WORK/'trials.bin')],check=True)
    a=np.fromfile(WORK/'trials.bin','i4').reshape(-1,12)
    trials=pl.DataFrame(a,schema=['doc','outer','inner','winner','a1','b1','b2','a2','p0','p1','p2','p3'],orient='row')
    ro=pl.read_parquet(SOURCE/'roster.parquet');d=trials.join(ro,on='doc',validate='m:1').sort('feed_id','outer','inner')
    assert (d['p0']+d['p3']==d['p1']+d['p2']).all() and d['feed_id'].n_unique()==d['user_id'].n_unique()
    d.write_parquet(WORK/'trials.parquet')
    r=dict(source_candidates=int((WORK/'rows.bin').stat().st_size//16),trials=len(d),buyers=d['user_id'].n_unique(),outer_wins=int(d['winner'].sum()),
           same_category=int((d['outer']//64==d['inner']//64).sum()),gap=int((d['p3']-d['p0']).max()))
    (HERE/'data.json').write_text(json.dumps(r,indent=2)+'\n');print(r,flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--from-encoded',action='store_true')
    if ap.parse_args().from_encoded:finish()
    else:main()
