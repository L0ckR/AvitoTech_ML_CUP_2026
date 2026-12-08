"""Index exact listing interactions in the available histories of earlier independent buyers."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..shared_assortment.stage import WORK as SHARED, FILES, VFILES, KEY, ID

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-exact-covisits')
HIST = 'history__item_id'
KIND = 'history__event_type'
SOURCE = 'history__event_source'


def prepare():
    donors = pl.read_parquet(SHARED / 'donors.parquet').sort('doc')
    queries = pl.read_parquet(SHARED / 'query.parquet')
    qmeta = queries.select('q', KEY, 'user_id', 'timestamp', 'wave').unique().sort('q')
    assert np.array_equal(qmeta['q'], np.arange(len(qmeta)))
    known = qmeta.filter(pl.col('user_id') > 0)['user_id']
    assert not donors['user_id'].is_in(known.implode()).any()
    assert donors['timestamp'].max() < qmeta['timestamp'].min()
    frames = []
    for wave, paths in [('h', FILES), ('v', VFILES)]:
        part = qmeta.filter(pl.col('wave') == wave)
        got = (pl.scan_parquet(paths).select(KEY, HIST)
               .filter(pl.col(KEY).is_in(part[KEY].implode())).collect())
        frames.append(part.join(got, on=KEY, validate='1:1'))
    query = pl.concat(frames).sort('q')
    history = (query.select('q', HIST, pl.int_ranges(0, pl.col(HIST).list.len()).alias('age'))
               .explode(HIST, 'age').filter(pl.col(HIST) > 0)
               .unique(['q', HIST], keep='first', maintain_order=True).sort('q', 'age'))
    terms = np.unique(np.r_[queries[ID].to_numpy(), history[HIST].to_numpy()])
    terms = terms[terms > 0]
    lookup = np.full(terms.max()+1, -1, dtype='i4')
    lookup[terms] = np.arange(len(terms), dtype='i4')
    np.column_stack((history['q'], lookup[history[HIST].to_numpy()], history['age'])).astype('i4').tofile(WORK/'history.bin')
    np.column_stack((queries['q'], lookup[queries[ID].to_numpy()])).astype('i4').tofile(WORK/'query.bin')
    np.save(WORK / 'terms.npy', terms)
    qmeta.write_parquet(WORK / 'queries.parquet')
    return donors, lookup, len(terms), len(queries), len(history)


def main():
    WORK.mkdir(exist_ok=True)
    donors, lookup, terms, nquery, nhistory = prepare()
    keys = donors[KEY].to_numpy()
    assert np.array_equal(donors['doc'], np.arange(len(donors)))
    assert (np.diff(keys)>0).all()
    n = 0
    length = np.full(len(donors), -1, dtype='i4')
    with (WORK / 'postings.bin').open('wb') as stream:
        for j, path in enumerate(FILES):
            df = pl.read_parquet(path, columns=[KEY, HIST, KIND, SOURCE])
            index = np.searchsorted(keys, df[KEY].to_numpy())
            use = keys[index.clip(max=len(keys)-1)] == df[KEY].to_numpy()
            part = df.with_columns(pl.Series('doc',index.astype('i4'))).filter(pl.Series(use))
            length[index[use]] = part[HIST].list.len().to_numpy()
            z = (part.select('doc', HIST, KIND, SOURCE, pl.int_ranges(0, pl.col(HIST).list.len()).alias('age'))
                 .explode(HIST,KIND,SOURCE,'age').filter((pl.col(HIST)>0) & (pl.col(HIST)<len(lookup))))
            ids = lookup[z[HIST].to_numpy()]
            z = (z.with_columns(pl.Series('term',ids)).filter(pl.col('term')>=0)
                 .unique(['doc','term'],keep='first',maintain_order=True))
            flags = ((z[KIND].to_numpy()==1)&(z[SOURCE].to_numpy()==1)).astype('i4')
            np.column_stack((z['term'], z['doc'], z['age'].to_numpy()+256*flags)).astype('i4').tofile(stream)
            n += len(z)
            if (j+1)%128==0:
                print('parts',j+1,'postings',n,flush=True)
    assert length.min()>=0 and length.max()<=256
    length.tofile(WORK/'length.bin')
    stats = dict(donors=len(keys), terms=terms, postings=n, query_rows=nquery, query_history=nhistory,
                 donor_history_events=int(length.astype('i8').sum()), donor_max_timestamp=int(donors['timestamp'].max()))
    (HERE/'index.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats,flush=True)


if __name__=='__main__': main()
