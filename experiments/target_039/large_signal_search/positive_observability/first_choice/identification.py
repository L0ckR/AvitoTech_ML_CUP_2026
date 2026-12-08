"""Assess scope of chronology-specific supervision under stronger snapshot and near-alternative restrictions."""
import numpy as np
from .roster import WORK,write


def main():
    q=np.load(WORK/'roster.npz');result={}
    for flag,split in [('early',1),('new_late',2)]:
        for name,test in [('all',q['gap']>0),('one_hour',q['gap']<=3600),('one_day',q['gap']<=86400),
                          ('full_overlap',q['strict']==1),('same_code_cat_pos10',(q['match_code']!=0)&(q['match_cat']!=0)&(q['match_pos_gap']<=10))]:
            sel=(q['split']==split)&test;diff=sel&(q['first']!=q['top']);gap=(q['first_pos']-q['top_pos'])[diff]
            result[flag+'_'+name]=dict(menus=int(sel.sum()),different_from_uppermost=int(diff.sum()),
                    multi_positive=int((sel&(q['count']>1)).sum()),first_ordinal_if_different=np.bincount(q['ordinal'][diff],minlength=4).tolist(),
                    median_logged_position_gap_if_different=float(np.median(gap)) if len(gap) else None,
                    differing_from_terminal=int((sel&(q['first']!=q['terminal'])).sum()),
                    different_from_ordinal_sham=int((sel&(q['first']!=q['shuffled'])).sum()))
    write('identification-by-horizon',result)
if __name__=='__main__':main()
