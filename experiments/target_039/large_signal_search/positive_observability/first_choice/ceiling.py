"""Ceilings for the recorded first event and for specific frozen official orders only."""
import json
import numpy as np

from .evaluate import corrections
from .roster import HERE,WORK,write
from ..browsing_passes.next_choice.data import ARCHIVE
from ...target_guided_updates.evaluate import assess


def main():
    d=dict(np.load(ARCHIVE));res=json.loads((HERE/'official.json').read_text());q=dict(np.load(WORK/'roster.npz'))
    n=np.diff(d['off']);gr=np.repeat(np.arange(len(n)),n);z=corrections('val',d['off'])
    src={}
    for k,p in [(1,'early'),(2,'new_late')]:
        m=q['split']==k;gap=q['first'][m]!=q['top'][m]
        src[p]=dict(menus=int(m.sum()),top_positive_accuracy=float(1-gap.mean()),
                    maximum_improvement_in_source_first_top1=float(gap.mean()))
    report={}
    for p in ('early','late'):
        idx=np.flatnonzero(d[p][gr]);f,i,y,b=[d[k][idx] for k in ('f','i','y','b')]
        ref=assess(b,f,i,y)['ndcg'];r={}
        for arm in ('first_minus_top','first_minus_ordinary','top_minus_ordinary','first','top'):
            for tag,dose in [('unit',1.),('selected',res['dose'][arm])]:
                a=assess((b.astype('f8')+dose*z[arm][idx]).astype('f4'),f,i,y)['ndcg'];diff=a-ref
                r[arm+'_'+tag]={'dose':dose,'mean':float(diff.mean()),
                          'per_feed_oracle_against_base':float(np.maximum(0.,diff).mean()),'largest_loss_abs':float(-diff.min())}
        report[p]=r
    write('ceilings',dict(source=src,official_specific_orders=report))
if __name__=='__main__':main()
