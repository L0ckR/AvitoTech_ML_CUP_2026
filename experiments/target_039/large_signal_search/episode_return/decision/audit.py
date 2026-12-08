"""Independent, literal reconstruction of topic actions on official held-out candidate rows."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.position_permutation.refit.evaluate import OFFICIAL, official_scorer
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import FIT_END,TUNE_END

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-episode-return')
ACTION = WORK/'decision/actions-held.parquet'
SEED = 4182206
REQUEST = ('p1','p2','p3')


class Feed:
    def __init__(self, data, scorer):
        # Sorting uses only real released logits and listing ID. Preserve the entire feed.
        self.data = data.sort(['logit','item_id'], descending=[True,False])
        self.nodes = self.data['group_node'].fill_null(-1).to_numpy()
        self.covered = self.data['covered'].to_numpy()
        self.items = self.data['item_id'].to_numpy()
        self.target = self.data['target'].to_numpy()
        self.logits = self.data['logit'].to_numpy()
        self.scorer = scorer
        self.size = len(self.items)
        self.base = self.score(self.target,self.logits)
        self.tied_scores = self.size - np.unique(self.logits).size
        self.base_order = self.score(self.target,-np.arange(self.size))
        self.cache = {}
        self.base_top=int(self.target[self.logits==self.logits.max()].min())
        self.levels=np.unique(self.logits,return_inverse=True)[1]

    def score(self, labels, scores):
        frame = pl.DataFrame({'feed_id':np.ones(self.size,np.int32),'target':labels,'score':scores})
        result = self.scorer(frame)
        assert result['groups']==1 and result['rows']==self.size and result['independent_numpy_check']=='passed'
        return result['ndcg']

    def gain(self,node):
        if node not in self.cache:
            rows=np.arange(self.size)
            take=rows[(self.nodes==node)&self.covered][:3]
            assert take.size
            remainder=np.delete(rows,take)
            order=np.concatenate([take,remainder])
            assert np.array_equal(np.sort(order),rows)
            assert bool(np.all(take[:-1]<take[1:])) and bool(np.all(remainder[:-1]<remainder[1:]))
            picked=self.items[take].tolist()
            # Encode the promoted block and original score levels exactly, including ties inside either block.
            scores=self.levels.copy()
            scores[take]+=self.size
            moved=self.score(self.target[order],scores[order])
            top=int(self.target[scores==scores.max()].min())
            self.cache[node]=(picked,moved-self.base,top-self.base_top)
        return self.cache[node]


def main():
    actions=pl.read_parquet(ACTION,columns=['feed_id','node',*REQUEST,'gain','first_gain']).sort('feed_id','node')
    assert not actions.select('feed_id','node').is_duplicated().any()
    assert actions['gain'].is_finite().all()
    rank=pl.read_parquet(WORK/'ranking.parquet',columns=['feed_id','item_id','group_node','covered'])
    raw,_,_,scores,_=baselines()
    official=raw.select('feed_id','item_id','target','timestamp').with_columns(pl.Series('logit',scores['choice_release']))
    held=official.filter(pl.col('timestamp')>FIT_END).join(rank,on=['feed_id','item_id'],how='left',validate='1:1')
    assert not held['covered'].null_count() and held['feed_id'].n_unique()==6880
    assert not len(actions.select('feed_id').unique().join(held.select('feed_id').unique(),on='feed_id',how='anti'))
    valid=actions.filter(pl.col('node')>=0)
    rng=np.random.default_rng(SEED)
    examples=valid[rng.choice(len(valid),500,replace=False)].sort('feed_id','node')
    feed_ids=np.sort(held['feed_id'].unique().to_numpy())
    oracle_ids=rng.choice(feed_ids,20,replace=False)
    subset=held.filter(pl.col('feed_id').is_in(pl.Series(np.union1d(examples['feed_id'].to_numpy(),oracle_ids)).implode()))
    scorer=official_scorer()
    feeds={int(frame['feed_id'][0]):Feed(frame,scorer) for frame in subset.partition_by('feed_id',maintain_order=False)}
    errors=[];first_errors=[];roles={'1':0,'2':0,'3':0};waves={'early':0,'late':0}
    for row in examples.iter_rows(named=True):
        feed=feeds[row['feed_id']]
        expected,gain,first_gain=feed.gain(row['node'])
        reported=[row[name] for name in REQUEST]
        assert reported==expected+[-1]*(3-len(expected)), (row,expected)
        roles[str(len(expected))]+=1
        wave='early' if feed.data['timestamp'][0]<=TUNE_END else 'late'
        waves[wave]+=1
        errors.append(abs(gain-row['gain']));first_errors.append(abs(first_gain-row['first_gain']))
    assert max(first_errors)==0
    if max(errors)>4e-7:raise ValueError(f'Official gain differs for sampled actions: max_abs={max(errors)}')
    oracle_errors=[];counts=[];empty=0;receipts=[]
    for feed_id in oracle_ids:
        feed=feeds[int(feed_id)]
        reported=valid.filter(pl.col('feed_id')==int(feed_id))
        nodes = []
        for node in np.unique(feed.nodes[feed.covered]):
            take=np.flatnonzero((feed.nodes==node)&feed.covered)[:3]
            if not np.array_equal(take,np.arange(len(take))):
                nodes.append(node)
        np.testing.assert_array_equal(np.sort(reported['node'].to_numpy()),nodes)
        actual=0.
        for node in nodes:
            _,gain,_=feed.gain(int(node));actual=max(actual,gain)
        expected=max(0.,max(reported['gain'].to_list(),default=0.))
        oracle_errors.append(abs(expected-actual));counts.append(len(nodes))
        if not len(nodes):empty+=1
        receipts.append(dict(feed_id=int(feed_id),size=feed.size,legal_topics=len(nodes),oracle_gain=float(actual),table_gain=float(expected)))
    if max(oracle_errors)>4e-7:raise ValueError(f'Oracle differs: max_abs={max(oracle_errors)}')
    report={'seed':SEED,'action_rows':len(actions),'sampled_actions':len(examples),'sampled_feed_count':examples['feed_id'].n_unique(),
            'waves_in_action_sample':waves,'selected_block_size_counts':roles,'maximum_official_ndcg_gain_error':max(errors),
            'mean_official_ndcg_gain_error':float(np.mean(errors)),'maximum_first_gain_error':int(max(first_errors)),
            'original_order':{'ties_in_all_audited_feeds':sum(f.tied_scores for f in feeds.values()),
                    'max_difference_native_score_versus_stable_order':max(abs(f.base-f.base_order) for f in feeds.values())},
            'oracle':{'random_held_feeds':len(oracle_ids),'evaluated_topic_actions':int(sum(counts)),
              'feeds_without_a_legal_action':empty,'maximum_gain_error':max(oracle_errors),'receipts':receipts},
            'input_sha256':{p.name:digest(p) for p in [ACTION,WORK/'ranking.parquet',OFFICIAL]}}
    (HERE/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('official gain max discrepancy',max(errors),'oracle discrepancy',max(oracle_errors),'topic actions',int(sum(counts)),flush=True)


if __name__=='__main__':main()
