"""Correct the complete ten-recipe screening family; never select by late only."""

import json
import numpy as np
import polars as pl

from discover import HERE, digest, save_json
from direct_ndcg import holm


def main():
    sources=[('conditional_blend',HERE/'direct_statistics.csv'),
             ('expanded_prior',HERE.parent/'prior_expansion_20261117/statistics.csv'),
             ('embedding_recovery',HERE/'recovery_statistics.csv')]
    records=[]
    for family,path in sources:
        table=pl.read_csv(path)
        for recipe in table['recipe'].unique(maintain_order=True):
            rows=table.filter(pl.col('recipe')==recipe).to_dicts()
            assert len(rows)==2
            bysplit={'tune' if row['split'] in ('discovery_tune','tuning') else 'late':row for row in rows}
            assert set(bysplit)=={'tune','late'}
            record={'family':family,'recipe':recipe,
                    'p_replication_max':max(row['p_signflip'] for row in rows),
                    'both_positive':all(row['delta_ndcg']>0 for row in rows),
                    'tune_delta':bysplit['tune']['delta_ndcg'],'late_delta':bysplit['late']['delta_ndcg'],
                    'tune_ci95':[bysplit['tune']['ci95_low'],bysplit['tune']['ci95_high']],
                    'late_ci95':[bysplit['late']['ci95_low'],bysplit['late']['ci95_high']],
                    'source':str(path.relative_to(HERE.parent)), 'source_sha256':digest(path)}
            records.append(record)
    assert len(records)==10
    adjusted=holm(np.array([r['p_replication_max'] for r in records]))
    for record,p in zip(records,adjusted):
        record['p_global_holm_10']=float(p)
        record['passes_replicated_positive_effect_rule']=bool(record['both_positive'] and p<=.05)
    summary={'state':'completed','no_models_trained':True,'new_test_submissions_generated':False,
             'rule':'Positive delta on both slices, then Holm across all 10 recipes applied to max(two-sided tune p, two-sided late p).',
             'recipes':records,'supported_improvements':[r['recipe'] for r in records if r['passes_replicated_positive_effect_rule']],
             'interpretation':'No ranking improvement met the screening rule. Structural missingness facts are separately supported; they are not NDCG-gain claims.',
             'hypotheses_for_user_selection':[
               {'id':'local_tree_refinement','status':'unconfirmed_optional','evidence':'Near-tie local swaps: positive on both slices, but tune uncertainty and global multiplicity prevent confirmation. Highest-priority optional follow-up among measured ideas.','training':'Requires user selection before learning a reranker or gate; avoid training on reused evaluation labels.'},
               {'id':'missing_aware_history','status':'structural_evidence_only','evidence':'Missing embedding patterns replicate across val/test and event codes. Direct past-vector replacement failed to improve both slices. Current NN already sees zero vectors and event codes.','training':'Only consider explicit missing token/recovery-aware retraining after user selection; no demonstrated gain yet.'},
               {'id':'expanded_past_item_priors','status':'fixed_corrections_rejected','evidence':'Past item coverage grows with 64 shards, but all four fixed engagement corrections lose on both slices.','training':'Adding expanded priors as learned features remains untested; not prioritized before user selection.'},
               {'id':'item_adjacency_graph','status':'reject_current_form','evidence':'Only34/662210 evaluated candidate rows have nonzero graph feature with current16-shard history graph.'},
               {'id':'category_transition_and_history_counts','status':'no_replicated_new_signal','evidence':'No novel feature in19-family screen replicates with same-sign corrected association; related category/event counts already failed earlier trained ablations.'}],
             'limitations':['All labeled slices reused; protocols were frozen within an adaptive research campaign, not before the whole campaign.','Holm does not repair historical validation reuse.','Sign-flip p and bootstrap intervals are approximate finite-sample uncertainty diagnostics.','A failed fixed input intervention or score correction does not determine the effect of a future retrained model.'],
             'artifacts':{'direct':'direct_results.json','recovery':'recovery_results.json','priors':'../prior_expansion_20261117/results.json','exploratory_residuals':'exploratory_residuals.json','inventory':'data_inventory.json','numerical_audit':'audit_corrections.json','negative_controls':'negative_controls_v2.json'}}
    save_json(HERE/'combined_results.json',summary)
    print(json.dumps({'recipes':len(records),'supported_improvements':summary['supported_improvements'],
                      'global_holm_p':{r['recipe']:r['p_global_holm_10'] for r in records}},indent=2))


if __name__=='__main__':main()
