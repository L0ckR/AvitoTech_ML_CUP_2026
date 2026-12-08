"""Reconstruct admissible recent donors and look for time ambiguity before reading any prediction flags."""
from datetime import datetime,timezone
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..data import SHARED,FILES,VFILES
from ...shared_assortment.stage import DONOR_END
from .raw import HERE

LOCAL=Path('/tmp/avito-recent-witness-independent')
TEST=sorted(Path('/tmp/avito-ml-cup-2026/neural-raw/test/impressions').glob('*.parquet'))


def utc(t):
    return datetime.fromtimestamp(int(t),timezone.utc).isoformat()


def run():
    LOCAL.mkdir(exist_ok=True)
    train=pl.scan_parquet(FILES).select('feed_id','user_id','timestamp').collect()
    val=pl.scan_parquet(VFILES).select('feed_id','user_id','timestamp').collect()
    test=pl.scan_parquet(TEST).select('feed_id','user_id','timestamp').collect()
    late=train.filter((pl.col('timestamp')>=DONOR_END)&(pl.col('user_id')>0)&~pl.col('user_id').is_in(val['user_id'].unique().implode()))
    max_rows=late.filter(pl.col('timestamp')==pl.col('timestamp').max().over('user_id')).sort('user_id','feed_id')
    chosen=max_rows.unique('user_id',keep='first',maintain_order=True)
    max_rows.write_parquet(LOCAL/'all_latest.parquet')
    known=chosen['user_id']; nmax=chosen['timestamp'].max();ordinary=pl.read_parquet(SHARED/'held.parquet');older=pl.read_parquet(SHARED/'donors.parquet',columns=['user_id'])
    assert nmax<val['timestamp'].min() and nmax<test['timestamp'].min()
    report=dict(train_feeds=len(train),cut_utc=utc(DONOR_END),recent_eligible_snapshots=len(late),eligible_distinct_users=len(chosen),min_donor=utc(chosen['timestamp'].min()),max_donor=utc(nmax),official_val_start_utc=utc(val['timestamp'].min()),official_test_start_utc=utc(test['timestamp'].min()),seconds_before_val=int(val['timestamp'].min()-nmax),seconds_before_test=int(test['timestamp'].min()-nmax),users_with_tied_latest=int(max_rows.filter(pl.len().over('user_id')>1)['user_id'].n_unique()),redundant_tied_rows=len(max_rows)-len(chosen),known_validation_buyer_overlap=int(val['user_id'].is_in(known.implode()).sum()),test_feeds_whose_buyer_is_donor=int(test['user_id'].is_in(known.implode()).sum()),recent_donors_in_old_bank=int(known.is_in(older['user_id'].implode()).sum()),ordinary_held_query_feeds=len(ordinary),ordinary_held_queries_before_or_tied_max_donor=int((ordinary['timestamp']<=nmax).sum()))
    (HERE/'recent-time.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
if __name__=='__main__':run()
