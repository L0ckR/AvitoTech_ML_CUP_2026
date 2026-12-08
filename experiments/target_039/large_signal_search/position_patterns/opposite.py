"""Explore the complementary high-likelihood mask class, including temporal replication."""
import json
import polars as pl
from .analyze import matched
from .extract import WORK,CUT,HERE


def main():
    d=pl.read_parquet(WORK/'gate.parquet');out={}
    for threshold in (.65,.8):
        for period,test in [('old',pl.col('time')<CUT),('new',pl.col('time')>=CUT)]:
            cut=d.filter(test).with_columns((pl.col('shape')>=threshold).alias('select'));stats={}
            for band,req in [('all',pl.lit(True)),('short',pl.col('n')<=50),('mid',pl.col('n').is_between(51,119)),('long',pl.col('n')>=120)]:
                g=cut.filter(req);a=matched(g.drop_nulls('central80'));b=matched(g)
                stats[band]=dict(eligible=len(g),select=g['select'].sum(),pairs=len(a),rank_bias=[b[k].mean() for k in ['rank_bias','rank_bias_ctrl']],central80=[a[k].mean() for k in ('central80','central80_ctrl')],pit=[a[k].mean() for k in ('observed_pit','observed_pit_ctrl')],rho=[a[k].mean() for k in ('rho','rho_ctrl')],interior=[b['interior_bias_sum'+k].sum()/b['interior_pos'+k].sum() for k in ('','_ctrl')])
            out[period+str(threshold)]=stats
    (HERE/'opposite.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
