"""Read all published receipts and check coverage, original native roster and file integrity on all 512 shards."""
from collections import defaultdict
from datetime import date,timedelta
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from . import export as ex
from . import full


def stage():
    start=time.monotonic();cut=date(1970,1,1);report=json.loads(full.FINAL.read_text());status=json.loads(full.STATUS.read_text())
    assert status['n']==status['next_schedule_index']==512 and status['ready']==list(range(512))
    assert status['source_sha']==report['source_sha'] and status['order_sha']==report['schedule_sha']
    sums=defaultdict(lambda:dict(feeds=0,rows=0,sequential=0,total_seen=0));caps=own=previous=bytes_=feeds=rows=0
    all_sha=hashlib.sha256();coverage=np.zeros(8,dtype='i8')
    for shard in status['order']:
        target=ex.path(shard);card=json.loads(target.with_suffix('.json').read_text());values=ex.read_part(shard,check_hash=True)
        native_feeds=ex.arr('train',shard,'feed');iid=ex.arr('train',shard,'iid')
        assert len(values)==len(iid)==card['rows'] and len(native_feeds)==card['feeds']
        assert card['compact_bytes']==target.stat().st_size and card['source_sha']==report['source_sha']
        nonzero=np.count_nonzero(values,axis=0); np.testing.assert_array_equal(nonzero,card['rows_nonzero_by_field'])
        coverage+=nonzero;feeds+=len(native_feeds);rows+=len(iid);bytes_+=target.stat().st_size
        all_sha.update((card['native_key_sha256']+card['float32_sha256']).encode())
        caps+=card['sequence_rows_over_cap'];own+=card['removed_own_occurrences'];previous+=card['rows_using_earlier_snapshots']
        for day,v in card['by_day'].items():
            dest=sums[(cut+timedelta(days=int(day))).isoformat()]
            for name,count in v.items():dest[name]+=count
            assert len(dest)==4
    assert (all_sha.hexdigest(),feeds,rows,bytes_)==(report['receipt_sha'],report['feeds'],report['rows'],report['compressed_bytes'])
    assert sum(v['rows'] for v in sums.values())==rows and sum(v['feeds'] for v in sums.values())==feeds
    assert sum(v['sequential'] for v in sums.values())==coverage[0] and sum(v['total_seen'] for v in sums.values())==coverage[3]
    np.testing.assert_array_equal(coverage,report['nonzero_by_field']);earliest=sums[min(sums)]
    assert earliest['sequential']==earliest['total_seen']==0 and len(sums)>1
    payload=dict(full_report_sha=hashlib.sha256(full.FINAL.read_bytes()).hexdigest(),roster_feature_sha=all_sha.hexdigest(),
                 feeds=feeds,rows=rows,parts=len(status['order']),bytes=bytes_,fields=ex.FIELDS,by_day=dict(sorted(sums.items())),
                 batch_seconds=[b['seconds'] for b in status['batches']],
                 sequence_coverage=float(coverage[0]/rows),population_coverage=float(coverage[3]/rows),
                 removed_own_occurrences=own,rows_using_prior_not_latest_snapshot=previous,rows_above_sequence_cap=caps,
                 full_reload_seconds=time.monotonic()-start)
    ex.atomic_json(ex.HERE/'full-audit.json',payload)
    print({k:payload[k] for k in ('parts','feeds','rows','bytes','sequence_coverage','population_coverage','full_reload_seconds')},flush=True)
    return payload


if __name__=='__main__':stage()
