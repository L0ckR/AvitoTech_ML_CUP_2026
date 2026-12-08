"""Count randomized slates for which a later randomized history could document the outside action."""
import json
from collections import Counter
import numpy as np
import polars as pl
from .data import VFILES,H,HERE,VAL,Codebook
from ..choice_expert.evaluate import FIT_END,TUNE_END
from experiments.target_039.retrieval.action_coverage.collect import anchored_prefix

def main():
    data=pl.read_parquet(VFILES,columns=['feed_id','timestamp','user_id','item_id','category_id','item_id__embedding_idx',*H]).filter(pl.col('user_id')>0).sort('user_id','timestamp','feed_id')
    rows=data.filter(pl.len().over('user_id')>=2);book=Codebook(VAL)
    result={k:Counter() for k in ['prior','early','late']}
    for g in rows.partition_by('user_id'):
        count=Counter(g['timestamp'].to_list());records=g.rows(named=True)
        for a,b in zip(records,records[1:]):
            gap=b['timestamp']-a['timestamp']
            if count[b['timestamp']]!=1 or count[a['timestamp']]!=1 or gap<=0 or gap>72*3600:continue
            wave='late' if a['timestamp']>TUNE_END else 'early' if a['timestamp']>FIT_END else 'prior'
            out=result[wave];out['pairs']+=1
            hcols=(H[0],H[3],H[4])
            old=tuple(zip(*(a[k] for k in hcols)));new=tuple(zip(*(b[k] for k in hcols)))
            nxt=anchored_prefix(old,new)
            if nxt is None:continue
            out['aligned']+=1;seen=set(a[H[0]])|set(a['item_id'])
            for j in range(len(nxt)-1,-1,-1):
                it,kind,src=nxt[j]
                if it<=0 or it in seen:continue
                seen.add(it)
                if kind==1 and src==1:
                    out['has_new_external_action']+=1
                    node=book.nodes([b[H[1]][j]],[b[H[2]][j]])[0]
                    offered=np.unique(book.nodes(a['item_id__embedding_idx'],a['category_id']))
                    if node>=0 and node in offered and len(offered[offered>=0])>=2:out['eligible']+=1
                    break
    fields=['pairs','aligned','has_new_external_action','eligible']
    result={k:{n:int(v[n]) for n in fields} for k,v in result.items()}
    (HERE/'official-hindsight-coverage.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

if __name__=='__main__':main()
