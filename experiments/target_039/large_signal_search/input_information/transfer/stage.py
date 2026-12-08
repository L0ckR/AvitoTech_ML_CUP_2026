"""Attribute a source-less action to a preceding known source on the same item."""
import argparse
import json
from pathlib import Path
import numpy as np
from ...sequential_transducer.data import Shard, parts, vectors

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-input-information-transfer')
CURRENT = Path('/tmp/avito-metric-policy/data.npz')
SCOPE = ('fit', 'cal', 'early', 'late')


def contacts(ids, cat, typ, src):
    """Return younger event, nearest older observed exact item, matched other item."""
    pos = np.arange(len(ids))
    older = pos[None, :] > pos[:, None]
    known = older & (src[None, :] > 0) & (ids[None, :] > 0)
    exact = known & (ids[:, None] == ids[None, :])
    p = np.flatnonzero(exact.any(axis=1))
    if not len(p):
        return (p,) * 3
    q = exact[p].argmax(axis=1)
    control = (known[p] & (ids[p, None] != ids[None, :]) &
               (cat[q, None] == cat[None, :]) & (typ[q, None] == typ[None, :]))
    ok = control.any(axis=1)
    p, q, control = p[ok], q[ok], control[ok]
    dist = abs(q[:, None] - pos)
    other = np.where(control, dist, 1000).argmin(axis=1)
    return p, q, other


def unit(v):
    v = np.asarray(v, 'f4')
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.)


def accumulate(weights, cell, source):
    # Each repeated item has one vote; hold unselected anchors at zero.
    count = np.zeros((len(cell),18), 'f4')
    count[np.arange(len(cell)),3*cell+np.minimum(source,3)-1] = 1 / np.sqrt(len(cell))
    return weights @ count


def process(split, archive, full):
    bank = vectors(split) if full else None
    summary = {}
    tensor = None
    if full:
        feeds = archive['f'][archive['off'][:-1]]
        fields = {int(f):j for j,f in enumerate(feeds)}
        tensor = np.lib.format.open_memmap(WORK/'val.npy',mode='w+',dtype='f4',
                                          shape=(len(archive['f']),2,36))
        seen=np.zeros(len(feeds),bool)
    for part in parts(split)[::(16 if split=='train' else 1)]:
        sh = Shard(split,part)
        for j,histlen in enumerate(sh.hlen):
            if full:
                g = fields[int(sh.feed[j])]
                assert not seen[g]
                seen[g] = True
                tag = next((k for k in SCOPE if archive[k][g]),'other')
            else: tag=split
            if tag not in summary:
                summary[tag] = {'decision':np.zeros((128,128),'i8'),
                    'known_triplets': np.zeros((3,3,3),'i8'), 'known_source_exact':0,
                    'known_source_other':0, 'feeds':0,'active':0,'actions':0,
                    'distinct_anchors':0,'differing_source_anchors':0,
                    'feeds_differing_source':0,
                    'eligible_type':np.zeros(128,'i8'),'distance_exact':0,
                    'distance_other':0,'candidates_covered':0,'positive_covered':0}
            s=summary[tag];s['feeds']+=1
            if not histlen:continue
            n=int(histlen)
            ids,cat,typ,src=(getattr(sh,k)[j,:n].astype('i4') for k in ('hid','hcat','htype','hsource'))
            np.add.at(s['decision'],(typ,src),1)
            p,q,r=contacts(ids,cat,typ,src)
            if not len(p): continue
            known=src[p]>0
            v,a,b=(np.minimum(src[z[known]],3)-1 for z in (p,q,r))
            np.add.at(s['known_triplets'],(v,a,b),1)
            s['known_source_exact']+=int((src[p[known]]==src[q[known]]).sum())
            s['known_source_other']+=int((src[p[known]]==src[r[known]]).sum())
            p,q,r=(z[~known] for z in (p,q,r))
            if not len(p): continue
            s['actions']+=len(p)
            # Preserve youngest occurrence; count one original ID once per impression.
            first=np.sort(np.unique(ids[p],return_index=True)[1])
            p,q,r=p[first],q[first],r[first]
            s['active']+=1;s['distinct_anchors']+=len(p)
            np.add.at(s['eligible_type'],typ[p],1)
            difference=np.minimum(src[q],3)!=np.minimum(src[r],3)
            s['differing_source_anchors']+=int(difference.sum())
            s['feeds_differing_source']+=int(difference.any())
            s['distance_exact']+=int((q-p).sum());s['distance_other']+=int((r-p).sum())
            s['candidates_covered']+=int(sh.size[j])
            if not full:continue
            row=slice(sh.offset[j],sh.offset[j+1]);order=np.argsort(sh.iid[row],kind='stable')
            out=slice(archive['off'][g],archive['off'][g+1]);np.testing.assert_array_equal(archive['i'][out],sh.iid[row][order])
            np.testing.assert_array_equal(archive['y'][out],sh.target[row][order]);s['positive_covered']+=int(sh.target[row].sum())
            ii=sh.idx[row][order];hi=sh.hidx[j,p]
            cv=unit(bank[ii.clip(0)]);hv=unit(bank[hi.clip(0)])
            cv[ii<0]=0;hv[hi<0]=0
            sim=cv @ hv.T
            cat_match=(sh.cat[row][order,None]==cat[p]).astype('f4')
            mass=np.exp(5*sim) * (1+2*cat_match)
            mass=np.minimum(mass/mass.mean(axis=0),8.)
            mass-=mass.mean(axis=0)
            cat_match-=cat_match.mean(axis=0)
            group=np.where(np.isin(typ[p],[1,4,7]),0,np.where(np.isin(typ[p],[2,3]),1,2))
            cell=group*2+(p>=16)
            for arm,z in enumerate([q,r]):
                tensor[out,arm] = np.column_stack([accumulate(weights,cell,src[z]) for weights in [mass,cat_match]])
    if full:
        assert seen.all()
        tensor.flush()
    for record in summary.values():
        types, sources = np.nonzero(record['decision'])
        record['decision'] = record['decision'][:types.max()+1,:sources.max()+1]
        record['eligible_type'] = record['eligible_type'][:types.max()+1]
        if not full:record['positive_covered'] = None
    return {tag:{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in s.items()} for tag,s in summary.items()}


def main(splits):
    WORK.mkdir(exist_ok=True)
    d=dict(np.load(CURRENT))
    existing=HERE/'coverage.json'
    out=json.loads(existing.read_text()) if existing.exists() else {}
    for split in splits:
        out.update(process(split,d,split=='val'))
        (HERE/'coverage.json').write_text(json.dumps(out,indent=2)+'\n')
        print(split,[(k,v['feeds'],v['active'],v['distinct_anchors']) for k,v in out.items()],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('splits',nargs='*',default=['val','train','test'])
    main(parser.parse_args().splits)
