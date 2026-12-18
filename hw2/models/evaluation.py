"""Оценка кандидатогенерации на общей validation-когорте."""
import numpy as np
import pandas as pd


def candidate_recall(state,scored,anchors,known,validation,users,threshold,m=100):
    mapping=state['item_to_idx']
    anchor_map={uid:[mapping[str(i)] for i in g.anchor_id] for uid,g in anchors.groupby('user_id',sort=True)}
    seen={uid:{mapping[str(item)] for item in g.item_id} for uid,g in known.groupby('user_id',sort=True)}
    targets={uid:{mapping[str(item)] for item in g.loc[g.rating.eq(1),'item_id']} for uid,g in validation.groupby('user_id',sort=True)}
    lists={int(a):(g.b.to_numpy(),g.source_rrf.to_numpy(),g.relevance_score.to_numpy())
           for a,g in scored.groupby('a',sort=True)}
    rows=[]
    for uid in users:
        true=targets[uid]
        assert true and not (true & seen.get(uid,set()))
        before={};after={}
        for a in anchor_map[uid]:
            b,rrf,rel=lists.get(a,((),(),()))
            for i,s,r in zip(b,rrf,rel):
                i=int(i)
                if i not in seen[uid]:
                    before[i]=before.get(i,0.)+float(s)
                    if r>=threshold:after[i]=after.get(i,0.)+float(s)
        for name,pool in [('До фильтра',before),('После фильтра',after)]:
            top=sorted(pool,key=lambda i:(-pool[i],i))[:m]
            rows.append(dict(user_id=uid,stage=name,targets=len(true),candidates=len(pool),
                             recall_at_m=len(set(top)&true)/len(true),
                             recall_pool=len(set(pool)&true)/len(true),empty=not bool(pool)))
    per_user=pd.DataFrame(rows)
    report=per_user.groupby('stage',sort=False).agg(users=('user_id','size'),
        mean_user_pool=('candidates','mean'),empty_user_share=('empty','mean'),
        recall_at_m=('recall_at_m','mean'),recall_pool=('recall_pool','mean'))
    assert report.users.nunique()==1
    return report,per_user


def list_size_report(scored,threshold,all_anchors):
    rows=[]
    for name,part in [('До фильтра',scored),('После фильтра',scored[scored.relevance_score>=threshold])]:
        sizes=part.groupby('a').size().reindex(all_anchors,fill_value=0)
        rows.append(dict(stage=name,pairs=len(part),anchors=len(sizes),mean_list_length=sizes.mean(),
                         median_list_length=sizes.median(),empty_anchor_share=sizes.eq(0).mean()))
    return pd.DataFrame(rows).set_index('stage')
