"""Complete r02 source slates for genuine crossed choices, with exact original occurrences and priors."""
import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from features import candidate_features
from item_priors import add_item_priors
from ..bracketed_choices.native import CACHE as PRIOR_CACHE, PRIOR, groups
from ..market.graph import RAW_TRAIN, embeddings
from ..sequential_transducer.stage import inventory

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-crossed-slate-r02')
TRAJECTORY=Path('/tmp/avito-supervised-item-identity/trajectory-choice')
RUN=Path('/tmp/avito-fulltrain/results/train-r02/seed-42/run.json')
TAGS=('early-same','early-diff','late-same','late-diff','late-same-near','late-diff-near')
FEATURES=json.loads(RUN.read_text())['feature_names']
KEYS=['feed_id','item_id','pos']
HFIELDS={'hidx':('history__item_id__embedding_idx','i4'),'hcat':('history__category_id','i1'),'htype':('history__event_type','i1'),'hsource':('history__event_source','i1')}
FIELDS=('feed','uid','time','user','size','hlen','numeric','iid','idx','label','pos','cat',*HFIELDS)


def filehash(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def arr(path,key):return np.load(path/(key+'.npy'),mmap_mode='r')


def save_json(dst,value):
    tmp=dst.with_suffix('.partial.json');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(dst)


def rosters(mode):
    used=set();data={};idx={};pos={}
    for tag in TAGS:
        rows=arr(TRAJECTORY/tag,'roster'); positions=arr(TRAJECTORY/tag,'pos').reshape(-1,2,2)
        if mode=='pilot' and tag.startswith('early'):
            rng=np.random.default_rng(240621 if tag=='early-same' else 240622);indices=[]
            for n in rng.permutation(len(rows)):
                u,v=rows[n,4:].tolist()
                if u in used or v in used:continue
                indices.append(n);used.add(u);used.add(v)
                if len(indices)==4096:break
            assert len(indices)==4096;indices=np.array(indices,'i4')
        else:indices=np.arange(len(rows),dtype='i4')
        data[tag]=np.asarray(rows[indices]);idx[tag]=indices;pos[tag]=np.asarray(positions[indices])
    assert not np.intersect1d(np.vstack([data[t] for t in TAGS[:2]])[:,4:6],np.vstack([data[t] for t in TAGS[2:]])[:,4:6]).size
    return data,idx,pos


def build_block(job_spec):
    job,parts,fold,feeds,paths,root,bank=job_spec;directory=root/'parts'/f'{job:03d}'
    if (directory/'ready.json').is_file():return
    directory.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=directory) as dt:
        dt=Path(dt);rawfile=dt/'raw.parquet'
        wanted=pl.Series('feeds',feeds).implode()
        raw=pl.scan_parquet([paths[p] for p in parts]).filter(pl.col('feed_id').is_in(wanted)).collect().sort('feed_id');assert raw['feed_id'].n_unique()==len(raw)
        raw.write_parquet(rawfile,compression='lz4')
        numeric=candidate_features(rawfile,bank)
        z=raw.select('feed_id','item_id','pos','category_id','item_id__embedding_idx','target').explode('item_id','pos','category_id','item_id__embedding_idx','target')
        assert numeric.select(KEYS).equals(z.select(KEYS))
        p=PRIOR if fold is None else PRIOR_CACHE/f'prior-except-{fold}.parquet'
        unique_items=z['item_id'].unique().implode();priors=pl.scan_parquet(p).filter(pl.col('item_id').is_in(unique_items)).collect();numeric=add_item_priors(numeric,priors)
        features=np.nan_to_num(numeric.select(FEATURES).to_numpy().astype('f4'),nan=0.,posinf=0.,neginf=0.)
        feed=raw['feed_id'].to_numpy(); n=raw['item_id'].list.len().to_numpy().astype('i4');nh=raw['history__item_id__embedding_idx'].list.len().to_numpy().clip(0,256).astype('i4');assert np.all(n>0)
        cols=dict(feed=feed,uid=raw['user_id'].to_numpy(),time=raw['timestamp'].to_numpy(),user=np.array(raw['user_embedding'].to_list(),'i1'),size=n,hlen=nh,
            numeric=features,iid=z['item_id'].to_numpy(),idx=z['item_id__embedding_idx'].to_numpy(),pos=z['pos'].to_numpy().astype('i2'),label=z['target'].to_numpy().astype('i1'),cat=z['category_id'].to_numpy().astype('i1'))
        for k,(col,dtype) in HFIELDS.items():
            hh=raw[col].list.head(256);values=hh.explode().drop_nulls().to_numpy().astype(dtype); assert len(values)==nh.sum();cols[k]=values
        for k,v in cols.items():np.save(dt/(k+'.npy'),v)
        for k in FIELDS:(dt/(k+'.npy')).replace(directory/(k+'.npy'))
        save_json(directory/'ready.json',dict(rows=len(z),feeds=len(raw),history=int(nh.sum()),shards=parts,prior=str(p)))
    print('block done',job,len(feed),len(z),flush=True)


def pack(root,ro,ix,positions):
    parts=sorted((root/'parts').glob('[0-9][0-9][0-9]'));assert len(parts)==len(groups()) and all((p/'ready.json').is_file() for p in parts)
    for key in FIELDS:
        files=[arr(p,key) for p in parts];rows=sum(len(x) for x in files);shape=(rows,*files[0].shape[1:]);dest=root/(key+'.partial.npy')
        out=np.lib.format.open_memmap(dest,mode='w+',dtype=files[0].dtype,shape=shape);a=0
        for x in files:
            out[a:a+len(x)]=x;a+=len(x)
        out.flush();del out,files;dest.replace(root/(key+'.npy'))
    feed=arr(root,'feed');size=arr(root,'size');hlen=arr(root,'hlen');uid=arr(root,'uid');tm=arr(root,'time');ii=arr(root,'iid');pos=arr(root,'pos');lab=arr(root,'label')
    off=np.r_[0,size.cumsum(dtype='i8')];ho=np.r_[0,hlen.cumsum(dtype='i8')];np.save(root/'off.npy',off);np.save(root/'hoff.npy',ho)
    assert len(feed)==len(np.unique(feed)); lut=np.full(int(feed.max())+1,-1,'i4');lut[feed]=np.arange(len(feed),dtype='i4')
    keys=[]
    for t in TAGS:
        group=lut[ro[t][:,2:4]];assert np.all(group>=0) and np.array_equal(uid[group],ro[t][:,4:6]);times=tm[group]
        assert np.all(times<1789689600) if t.startswith('early') else np.all(times>=1789689600)
        slot=np.empty((len(group),2,2),'i2');rec=ro[t]
        for role,order in enumerate(((0,1),(1,0))):
            for col,ord_id in enumerate(order):
                gs=group[:,role];targets=rec[:,ord_id];position=positions[t][:,role,col]
                # Original positions are identifiers, not necessarily contiguous; lookup across the actual original occurrence list.
                for a in range(0,len(gs),1024):
                    s=slice(a,a+1024);g=gs[s];n=size[g];k=np.arange(n.max());ops=off[g,None]+np.minimum(k,n[:,None]-1)
                    matches=(k<n[:,None])&(ii[ops]==targets[s,None])&(pos[ops]==position[s,None])&(lab[ops]==(1-col))
                    assert np.all(matches.sum(1)==1),(t,role,col);slot[s,role,col]=matches.argmax(1)
        np.savez(root/(t+'.npz'),roster=rec,indices=ix[t],gids=group,positions=positions[t],slots=slot)
        keys.append(dict(tag=t,comparisons=len(rec),unique_feeds=int(np.unique(group).size),unique_buyers=int(np.unique(uid[group]).size)))
    return dict(shards=512,numeric_columns=FEATURES,history_limit=256,feeds=len(feed),candidates=len(ii),history_events=int(ho[-1]),groups=keys,raw_candidate_features_sha256=filehash(Path('features.py')),native_prior_default_sha256=filehash(PRIOR))


def prepare(mode,threads):
    root=WORK/mode;root.mkdir(parents=True,exist_ok=True);data,ix,pos=rosters(mode)
    feeds=np.unique(np.vstack(list(data.values()))[:,2:4]);paths=inventory('train');bank=embeddings(RAW_TRAIN)
    spec=[(j,parts,fold,feeds,paths,root,bank) for j,(parts,fold) in enumerate(groups())]
    with ThreadPoolExecutor(max_workers=threads) as pool:list(pool.map(build_block,spec))
    result=pack(root,data,ix,pos);result['mode']=mode
    save_json(root/'ready.json',result);save_json(HERE/(mode+'-data.json'),result);print('READY',result['feeds'],result['candidates'],flush=True)


class Source:
    def __init__(self,normalization,mode='pilot'):
        self.root=WORK/mode;self.report=json.loads((self.root/'ready.json').read_text());assert normalization['features']==FEATURES
        self.mean=np.asarray(normalization['mean'],'f4');self.scale=np.asarray(normalization['scale'],'f4');self.bank=embeddings(RAW_TRAIN)
        for k in (*FIELDS,'off','hoff'):setattr(self,k,arr(self.root,k))
        self.rosters={};self.indices={};self.gids={};self.positions={};self.slots={};self.sizes={}
        for tag in TAGS:
            with np.load(self.root/(tag+'.npz')) as z:
                for k,store in [('roster',self.rosters),('indices',self.indices),('gids',self.gids),('positions',self.positions),('slots',self.slots)]:store[tag]=z[k]
        for tag in ('early','late'):
            for store in (self.rosters,self.gids,self.positions,self.slots,self.indices):store[tag]=np.concatenate([store[tag+'-same'],store[tag+'-diff']])
        for tag,g in self.gids.items():self.sizes[tag]=self.size[g]

    @staticmethod
    def _take(off,sizes,g):
        n=sizes[g];k=np.arange(n.max());pad=k>=n[:,None];row=off[g,None]+np.minimum(k,np.maximum(n[:,None]-1,0));return row,pad

    def batch(self,tag,indices):
        import torch
        indices=np.asarray(indices,dtype='i8');g=self.gids[tag][indices].reshape(-1);c,cp=self._take(self.off,self.size,g);h,hp=self._take(self.hoff,self.hlen,g)
        h=h.clip(max=len(self.hidx)-1)
        def vectors(ix,pad):
            v=self.bank[np.maximum(ix,0)].astype('f4');v[(ix<0)|pad]=0.;return torch.from_numpy(v)
        def codes(x,pad):
            x=x.astype('i8');x[pad]=0;return torch.from_numpy(x)
        v=np.clip((self.numeric[c]-self.mean)/self.scale,-10,10);v[cp]=0.
        b=dict(user_embedding=torch.from_numpy(self.user[g].astype('f4')),candidate_embeddings=vectors(self.idx[c],cp),candidate_features=torch.from_numpy(v),candidate_category=codes(self.cat[c],cp),candidate_padding=torch.from_numpy(cp),
               history_embeddings=vectors(self.hidx[h],hp),history_category=codes(self.hcat[h],hp),history_type=codes(self.htype[h],hp),history_source=codes(self.hsource[h],hp),history_padding=torch.from_numpy(hp))
        return b,torch.from_numpy(self.slots[tag][indices].astype('i8'))


@lru_cache(maxsize=1)
def _source_locations():
    from ..supervised_item_identity.trajectory_choice.data import catalog
    _,part,local=catalog('train');return part,local,inventory('train'),{s:f for group,f in groups() for s in group}


def native_full_batch(tag,indices,normalization):
    """Read any original full-roster assignments on demand without materializing all 38M rows.

    Indices refer to the original early/late *stratum*, including early rows outside the pilot.
    Each call reads only the necessary shards. Use Source with --mode full for repeated epochs.
    """
    import torch
    from neural_data import FeedData,collate_feeds
    if tag not in TAGS:raise KeyError(tag)
    pick=np.asarray(indices,'i8').reshape(-1);ro=arr(TRAJECTORY/tag,'roster')[pick];want_pos=arr(TRAJECTORY/tag,'pos').reshape(-1,2,2)[pick]
    feed=np.unique(ro[:,2:4]);part,local,paths,prior_for=_source_locations();bank=embeddings(RAW_TRAIN);gather={};byprior={}
    for k in np.unique(part[feed]):
        target=feed[part[feed]==k];raw=pl.read_parquet(paths[int(k)])[local[target]];np.testing.assert_array_equal(raw['feed_id'],target)
        byprior.setdefault(prior_for[int(k)],[]).append(raw)
    with tempfile.TemporaryDirectory(dir=WORK) as dt:
        for fold,parts in byprior.items():
            raw=pl.concat(parts);path=Path(dt)/(str(fold)+'.parquet');raw.write_parquet(path,compression='lz4');numeric=candidate_features(path,bank)
            prior=PRIOR if fold is None else PRIOR_CACHE/f'prior-except-{fold}.parquet'
            priors=pl.scan_parquet(prior).filter(pl.col('item_id').is_in(numeric['item_id'].unique().implode())).collect()
            dataset=FeedData(RAW_TRAIN,history_limit=256,features=numeric,feature_names=FEATURES,prior_table=priors,files=[path]);dataset.set_normalization(normalization)
            for j,f in enumerate(dataset.feeds['feed_id']):
                a,b=dataset.offsets[j:j+2];gather[int(f)]=(dataset[j],dataset.keys['item_id'][a:b].to_numpy())
    batch=[];slots=np.empty((len(ro),2,2),'i8')
    for z,r in enumerate(ro):
        for h,order in enumerate(((0,1),(1,0))):
            ex,ids=gather[int(r[2+h])];batch.append(ex)
            for j,slot in enumerate(order):
                valid=np.flatnonzero((ids==r[slot])&(ex['position'].numpy()==want_pos[z,h,j])&(ex['target'].numpy()==1-j));assert len(valid)==1
                slots[z,h,j]=valid[0]
    batch=collate_feeds(batch);del batch['position'],batch['target'];return batch,torch.from_numpy(slots)


def audit(mode='pilot'):
    import torch
    from neural_data import FeedData,collate_feeds
    from neural_model import HistoryRanker
    from ..sequential_transducer.data import ROOT as stage
    from ..supervised_item_identity.trajectory_choice.data import catalog
    torch.set_num_threads(2)
    checkpoint=RUN.parent/'pretrained.pt';cp=torch.load(checkpoint,map_location='cpu',weights_only=True)
    source=Source(cp['normalization'],mode=mode)
    folders,part,local=catalog('train');files=inventory('train');rng=np.random.default_rng(519811)
    selections={t:np.sort(rng.choice(len(source.rosters[t]),2,replace=False)) for t in TAGS}
    # Cover at least one real occurrence in a leave-own-shard-prior override.
    source_prior_shards=np.array([fold for _,fold in groups() if fold is not None]); early=source.rosters['early-same']
    extra=np.flatnonzero(np.isin(part[early[:,2:4]],source_prior_shards).any(1))
    selections['early-same']=np.unique(np.r_[selections['early-same'],extra[0]])
    selected_feeds=np.unique(np.concatenate([source.rosters[t][sel,2:4].ravel() for t,sel in selections.items()]))
    by_feed={};by_prior={};prior_for={s:f for group,f in groups() for s in group}
    for k in np.unique(part[selected_feeds]):
        subset=selected_feeds[part[selected_feeds]==k];raw=pl.read_parquet(files[int(k)])[local[subset]]
        assert np.array_equal(raw['feed_id'],subset)
        by_prior.setdefault(prior_for[int(k)],[]).append(raw)
    assert any(f is not None for f in by_prior)
    model=HistoryRanker(**cp['model_params']).eval();model.load_state_dict(cp['state_dict'])
    max_feature=0.;max_logit=0.;numeric_checked=0;history_checked=0;qs=0;max_length_untruncated=0
    with tempfile.TemporaryDirectory(dir=source.root) as td:
        td=Path(td)
        for fold,slates in by_prior.items():
            raw=pl.concat(slates).sort('feed_id');rawfile=td/(str(fold)+'.parquet');raw.write_parquet(rawfile);num=candidate_features(rawfile,source.bank)
            max_length_untruncated=max(max_length_untruncated,int(raw['history__item_id'].list.len().max()))
            prior=PRIOR if fold is None else PRIOR_CACHE/f'prior-except-{fold}.parquet'
            selected_prior=pl.scan_parquet(prior).filter(pl.col('item_id').is_in(num['item_id'].unique().implode())).collect()
            canonical=FeedData(RAW_TRAIN,history_limit=256,features=num,feature_names=cp['feature_names'],prior_table=selected_prior,files=[rawfile]);canonical.set_normalization(cp['normalization'])
            for j,f in enumerate(canonical.feeds['feed_id']):by_feed[int(f)]=canonical[j]
        with torch.inference_mode():
            for tag,pick in selections.items():
                g=source.rosters[tag][pick,2:4].ravel();qs+=len(g);batch,slots=source.batch(tag,pick); b=collate_feeds([by_feed[int(f)] for f in g]);
                assert set(batch)==set(b)-{'target','position'}
                for key in batch:
                    if key=='candidate_features':
                        max_feature=max(max_feature,float(torch.max(torch.abs(b[key]-batch[key]))));torch.testing.assert_close(b[key],batch[key],rtol=2.e-6,atol=2.e-5)
                    else:torch.testing.assert_close(b[key],batch[key],rtol=0,atol=0)
                for j in range(len(g)):
                    ix=slots.reshape(-1,2)[j];assert torch.equal(b['target'][j,ix],torch.tensor([1.,0.]))
                    np.testing.assert_array_equal(b['position'][j,ix],source.positions[tag][pick].reshape(-1,2)[j]);numeric_checked+=int((~b['candidate_padding'][j]).sum());history_checked+=int((~b['history_padding'][j]).sum())
                dif=(model(batch)-model(b)).abs().max().item();max_logit=max(max_logit,dif);assert dif<2e-5,(tag,dif)
    banned=np.unique(np.concatenate([np.load(p,mmap_mode='r') for split in ('val','test') for p in (stage/split).glob('*/uid.npy')]));banned=banned[banned>0]
    assert np.all(source.uid>0) and not np.isin(source.uid,banned).any()
    rec=dict(checked_assignments=qs//2,full_slates=qs,different_source_feeds=len(selected_feeds),candidate_observations=numeric_checked,history_observations=history_checked,max_original_history=max_length_untruncated,
        max_abs_normalized_numeric_error=max_feature,max_abs_frozen_pretrained_logit_error=max_logit,all_embeddings_masks_and_codes_bitwise_equal=True,all_probed_choice_labels_and_positions_exact=True,
        excluded_known_official_buyers=len(banned),known_official_buyer_overlap=0,early_adaptation_unique_buyers=len(np.unique(source.rosters['early'][:,4:6])),early_vs_late_trainee_buyer_overlap=0,
        checkpoint_sha256=filehash(checkpoint),native_features_sha256=filehash(Path('features.py')),native_feed_data_sha256=filehash(Path('neural_data.py')),prior_folds_replayed=[int(k) for k in by_prior if k is not None],
        pretrained_seen_all_512_shards=True,pretrained_production_feeds=json.loads(RUN.read_text())['pretraining']['feeds'])
    save_json(HERE/(mode+'-audit.json'),rec);print('NATIVE AUDIT',rec,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=('pilot','full'),default='pilot');p.add_argument('--threads',type=int,default=3);p.add_argument('--audit',action='store_true');args=p.parse_args();audit(args.mode) if args.audit else prepare(args.mode,args.threads)
