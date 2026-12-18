"""PairLogit аттрактивности на наблюдаемых оценках после relevance-фильтра."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from .i2i import pair_features, FEATURE_NAMES

ATTR_FEATURE_NAMES = FEATURE_NAMES + ['anchor_log_users', 'candidate_log_users', 'candidate_positive_rate']


def make_groups(state, scored, anchors, ratings, threshold):
    mapping = state['item_to_idx']
    lists = {int(a): (g.b.to_numpy(), g.relevance_score.to_numpy()) for a,g in scored.groupby('a',sort=True)}
    feedback = {u: {mapping[str(i)]: int(y) for i,y in zip(g.item_id,g.rating)}
                for u,g in ratings.groupby('user_id',sort=True)}
    rows=[]; base=[]; group_id=0
    for uid, arows in anchors.groupby('user_id',sort=True):
        labels=feedback.get(uid,{})
        for anchor in arows.anchor_id:
            a=mapping[str(anchor)]
            b,scores=lists.get(a,((),()))
            before=[(int(i),int(labels[int(i)]),float(s)) for i,s in zip(b,scores) if int(i) in labels]
            # Общая оценочная группа задаётся до фильтра, а не наличием сохранённого позитива.
            if not any(y==1 for _,y,_ in before):continue
            kept=[(i,y,s) for i,y,s in before if s>=threshold]
            base.append((group_id,uid,a,len(before),sum(y for _,y,_ in before),len(kept),sum(y for _,y,_ in kept)))
            rows.extend((group_id,uid,a,i,y,s) for i,y,s in kept)
            group_id+=1
    frame=pd.DataFrame(rows,columns=['group_id','user_id','a','b','target','relevance_score'])
    groups=pd.DataFrame(base,columns=['group_id','user_id','a','before_rows','before_positives','after_rows','after_positives'])
    assert not frame.duplicated(['group_id','b']).any()
    return frame,groups


def attractiveness_features(state, frame, history):
    counts=np.asarray(state['item_users'].sum(axis=1)).ravel()
    mapping=state['item_to_idx']
    exposures=np.zeros(len(counts),dtype=np.float32)
    observed=history.groupby('item_id').size()
    for item,n in observed.items():exposures[mapping[str(item)]]=n
    prior=float(history.rating.mean())
    rate=(counts+10*prior)/(exposures+10)
    pair_index=pd.MultiIndex.from_frame(frame[['a','b']])
    unique=frame[['a','b']].drop_duplicates().reset_index(drop=True)
    x=pair_features(state,unique.a,unique.b)
    positions=pd.MultiIndex.from_frame(unique).get_indexer(pair_index)
    a,b=frame.a.to_numpy(dtype=int),frame.b.to_numpy(dtype=int)
    return np.column_stack([x[positions],np.log1p(counts[a]),np.log1p(counts[b]),rate[b]]).astype('float32')


def grouped_ndcg(frame,scores,groups,k=10):
    values=frame.assign(score=np.asarray(scores))
    results=dict.fromkeys(groups.group_id.tolist(),0.)
    for gid,g in values.groupby('group_id',sort=True):
        y=g.target.to_numpy();order=np.lexsort((g.b.to_numpy(),-g.score.to_numpy()))
        discounts=1/np.log2(np.arange(min(k,len(g)))+2)
        ideal=float(np.dot(np.sort(y)[::-1][:k],discounts))
        results[gid]=float(np.dot(y[order][:k],discounts))/ideal if ideal else 0.
    return pd.DataFrame({'group_id':list(results),'ndcg_at_10':list(results.values())}).merge(
        groups[['group_id','user_id']],on='group_id',validate='one_to_one')


def train_attractiveness(train_frame,train_x,train_groups,valid_frame,valid_x,valid_groups,output_dir,seed=42):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    both=train_frame.groupby('group_id').target.nunique()
    usable=both[both==2].index
    mask=train_frame.group_id.isin(usable).to_numpy()
    train=train_frame.loc[mask].copy()
    if len(usable)==0:raise ValueError('Нет обучающих групп с оценками обоих классов')
    pool=Pool(train_x[mask],label=train.target.to_numpy(),group_id=train.group_id.to_numpy(),feature_names=ATTR_FEATURE_NAMES)
    model=CatBoostRanker(iterations=400,depth=5,learning_rate=.05,loss_function='PairLogit',
                         l2_leaf_reg=5,random_seed=seed,thread_count=4,allow_writing_files=False)
    model.fit(pool,verbose=False)
    search=[]
    for trees in [50,100,200,400]:
        predicted=model.predict(valid_x,ntree_end=trees)
        metric=grouped_ndcg(valid_frame,predicted,valid_groups)
        search.append(dict(trees=trees,ndcg_at_10=metric.ndcg_at_10.mean()))
    search=pd.DataFrame(search)
    best=int(search.sort_values(['ndcg_at_10','trees'],ascending=[False,True]).iloc[0].trees)
    model.shrink(best);model.save_model(str(out/'attractiveness_model.cbm'))
    scores=model.predict(valid_x)
    relevance=grouped_ndcg(valid_frame,valid_frame.relevance_score,valid_groups)
    attractiveness=grouped_ndcg(valid_frame,scores,valid_groups)
    comparison=pd.DataFrame([
        dict(order='По релевантности',groups=len(valid_groups),rows=len(valid_frame),ndcg_at_10=relevance.ndcg_at_10.mean()),
        dict(order='По аттрактивности',groups=len(valid_groups),rows=len(valid_frame),ndcg_at_10=attractiveness.ndcg_at_10.mean())]).set_index('order')
    # Парный bootstrap по пользователям сохраняет зависимость anchors одного пользователя.
    difference=attractiveness.merge(relevance,on=['group_id','user_id'],suffixes=('_attr','_rel'))
    difference['delta']=difference.ndcg_at_10_attr-difference.ndcg_at_10_rel
    by_user=difference.groupby('user_id').agg(delta=('delta','sum'),groups=('group_id','size'))
    rng=np.random.default_rng(seed);boot=[]
    for _ in range(1000):
        sample=by_user.iloc[rng.integers(len(by_user),size=len(by_user))]
        boot.append(sample.delta.sum()/sample.groups.sum())
    ci=np.quantile(boot,[.025,.975])
    report=dict(seed=seed,loss='PairLogit',depth=5,learning_rate=.05,l2_leaf_reg=5,
        selected_trees=best,training_groups_total=len(train_groups),training_groups_used=len(usable),
        training_rows_used=len(train),validation_groups=len(valid_groups),
        validation_empty_groups=int(valid_groups.after_rows.eq(0).sum()),
        validation_groups_without_positive=int(valid_groups.after_positives.eq(0).sum()),
        delta_ndcg=float(difference.delta.mean()),delta_ci95=ci.tolist(),
        note='Validation used for checkpoint selection; bootstrap is descriptive, not an independent test.')
    (out/'attractiveness_config.json').write_text(json.dumps(report,indent=2))
    search.to_csv(out/'checkpoint_search.csv',index=False);comparison.to_csv(out/'comparison.csv')
    predictions=valid_frame.assign(attractiveness_score=scores)
    joblib.dump(predictions,out/'validation_predictions.joblib')
    joblib.dump(dict(train=train_frame,validation=valid_frame,train_groups=train_groups,validation_groups=valid_groups),out/'groups.joblib')
    return model,report,search,comparison,predictions
