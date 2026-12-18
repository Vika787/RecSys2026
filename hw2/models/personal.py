"""Пользовательские кандидаты, финальный бустинг и независимая оценка теста."""
from pathlib import Path
import gzip,csv,json
import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool

PERSONAL_FEATURES=['max_relevance','mean_relevance','support','source_rrf','log_positive_users','positive_rate','profile_cosine']


def known_items(frame,mapping):
    return {u:{mapping[str(i)] for i in g.item_id if str(i) in mapping} for u,g in frame.groupby('user_id',sort=True)}


def make_personal_pool(state,ranked,anchors,known,history,limit=100):
    mapping=state['item_to_idx'];seen=known_items(known,mapping)
    lists={int(a):g for a,g in ranked.groupby('a',sort=True)}
    counts=np.asarray(state['item_users'].sum(axis=1)).ravel()
    observed=np.zeros(len(counts),dtype=float)
    for i,n in history.groupby('item_id').size().items():observed[mapping[str(i)]]=n
    rate=(counts+10*history.rating.mean())/(observed+10)
    rows=[]
    for uid,group in anchors.groupby('user_id',sort=True):
        aa=[mapping[str(i)] for i in group.anchor_id]
        profile=state['dense'][aa].mean(axis=0)
        profile=profile/max(np.linalg.norm(profile),1e-8)
        pool={}
        for a in aa:
            if a not in lists:continue
            for r in lists[a].itertuples():
                b=int(r.b)
                if b in seen.get(uid,set()):continue
                if b not in pool:pool[b]=[0.,0.,0.,0,0.]
                x=pool[b];x[0]+=float(r.source_rrf);x[1]=max(x[1],float(r.relevance_score))
                x[2]+=float(r.relevance_score);x[3]+=1;x[4]+=1/(60+int(r.rank))
        # Общий пул не зависит от обучающих/отложенных целевых оценок.
        for b in sorted(pool,key=lambda i:(-pool[i][0],i))[:limit]:
            x=pool[b]
            rows.append((uid,b,x[1],x[2]/x[3],x[3],x[0],np.log1p(counts[b]),rate[b],
                         float(state['dense'][b]@profile),x[4]))
    frame=pd.DataFrame(rows,columns=['user_id','b']+PERSONAL_FEATURES+['attr_rrf'])
    assert not frame.duplicated(['user_id','b']).any()
    return frame


def targets_from_frame(frame,mapping):
    return {u:{mapping[str(i)] for i in g.loc[g.rating.eq(1),'item_id'] if str(i) in mapping}
            for u,g in frame.groupby('user_id',sort=True)}


def rankings(frame,score,k=10):
    ordered=frame.sort_values(['user_id',score,'b'],ascending=[True,False,True])
    return {u:g.b.to_numpy()[:k].tolist() for u,g in ordered.groupby('user_id',sort=True)}


def evaluate_top10(recommendations,targets,users,k=10):
    rows=[]
    for uid in users:
        true=targets[uid];top=recommendations.get(uid,[])[:k]
        assert true and len(top)==len(set(top))
        hits=np.array([i in true for i in top],dtype=float)
        dcg=(hits/np.log2(np.arange(len(top))+2)).sum()
        ideal=(1/np.log2(np.arange(min(k,len(true)))+2)).sum()
        rows.append((uid,len(true),len(top),hits.sum()/len(true),dcg/ideal))
    return pd.DataFrame(rows,columns=['user_id','targets','returned','Recall@10','NDCG@10'])


def fit_personal_ranker(train_pool,valid_pool,attr_train,validation,state,users,output_dir,seed=42):
    mapping=state['item_to_idx']
    labels={u:{mapping[str(i)]:int(y) for i,y in zip(g.item_id,g.rating)} for u,g in attr_train.groupby('user_id',sort=True)}
    train=train_pool.copy();train['label']=[labels.get(u,{}).get(int(b),-1) for u,b in zip(train.user_id,train.b)]
    train=train[train.label>=0].copy()
    usable=train.groupby('user_id').label.nunique();usable=set(usable[usable==2].index)
    train=train[train.user_id.isin(usable)].sort_values(['user_id','b'])
    assert len(usable)>0
    group_id=pd.factorize(train.user_id,sort=True)[0]
    model=CatBoostRanker(iterations=200,depth=5,learning_rate=.05,loss_function='PairLogit',
                         random_seed=seed,l2_leaf_reg=5,thread_count=4,allow_writing_files=False)
    model.fit(Pool(train[PERSONAL_FEATURES],label=train.label,group_id=group_id),verbose=False)
    targets=targets_from_frame(validation,mapping);search=[]
    for trees in [50,100,200]:
        frame=valid_pool.assign(personal_score=model.predict(valid_pool[PERSONAL_FEATURES],ntree_end=trees))
        metrics=evaluate_top10(rankings(frame,'personal_score'),targets,users)
        search.append(dict(trees=trees,ndcg_at_10=metrics['NDCG@10'].mean(),recall_at_10=metrics['Recall@10'].mean()))
    search=pd.DataFrame(search);best=int(search.sort_values(['ndcg_at_10','trees'],ascending=[False,True]).iloc[0].trees)
    model.shrink(best)
    out=Path(output_dir);out.mkdir(exist_ok=True,parents=True)
    model.save_model(str(out/'personal_ranker.cbm'));search.to_csv(out/'validation_search.csv',index=False)
    report=dict(seed=seed,features=PERSONAL_FEATURES,selected_trees=best,training_users=len(usable),
                training_observed_pairs=len(train),pool_limit=100,loss='PairLogit',
                depth=5,learning_rate=.05,l2_leaf_reg=5,
                stacking_policy='No attractiveness predictions on its own training labels used as final-ranker features')
    (out/'personal_config.json').write_text(json.dumps(report,indent=2))
    return model,report,search


def read_test_targets(path,state,anchors,all_train):
    mapping=state['item_to_idx'];allowed=set(anchors.user_id);seen=known_items(all_train,mapping)
    targets={};raw_users=raw_positives=0
    removed={'no_anchor':[set(),0],'outside_catalog':[set(),0],'known_item':[set(),0]}
    with gzip.open(path,'rt',encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            uid=row['userId'];ratings=json.loads(row['testRatings'].replace("'",'"'))
            assert all(type(y) is int and y in (0,1) for y in ratings.values())
            positive=[str(i) for i,y in ratings.items() if y==1]
            raw_users+=1;raw_positives+=len(positive)
            if uid not in allowed:
                removed['no_anchor'][0].add(uid);removed['no_anchor'][1]+=len(positive);continue
            eligible=set()
            for i in positive:
                reason='outside_catalog' if i not in mapping else 'known_item' if mapping[i] in seen.get(uid,set()) else None
                if reason:removed[reason][0].add(uid);removed[reason][1]+=1
                else:eligible.add(mapping[i])
            if eligible:targets[uid]=eligible
    audit=pd.DataFrame([dict(reason=k,affected_users=len(v[0]),excluded_positive_targets=v[1]) for k,v in removed.items()]).set_index('reason')
    summary=pd.Series({'selected_users':raw_users,'raw_positive_test_targets':raw_positives,
        'users_with_anchor':len(allowed),'anchored_users_without_eligible_test_positive':len(allowed-set(targets)),
        'evaluated_users':len(targets),'eligible_positive_test_targets':sum(map(len,targets.values()))},name='count')
    assert sum(map(len,targets.values()))+sum(v[1] for v in removed.values())==raw_positives
    return targets,audit,summary


def final_comparison(state,pool,model,history,all_train,targets):
    users=sorted(targets);mapping=state['item_to_idx'];seen=known_items(all_train,mapping)
    popularity=np.asarray(state['item_users'].sum(axis=1)).ravel()
    order=np.lexsort((np.arange(len(popularity)),-popularity))
    pop={}
    for u in users:
        top=[]
        for i in order:
            if i not in seen.get(u,set()):top.append(int(i))
            if len(top)==10:break
        pop[u]=top
    scored=pool.assign(personal_score=model.predict(pool[PERSONAL_FEATURES]))
    variants={'Популярность':pop,'i2i: релевантность':rankings(scored,'max_relevance'),
        'i2i: аттрактивность':rankings(scored,'attr_rrf'),'i2i + финальный CatBoost':rankings(scored,'personal_score')}
    reports=[];per_user=[]
    for name,recs in variants.items():
        for u,top in recs.items():assert not (set(top)&seen.get(u,set()))
        values=evaluate_top10(recs,targets,users)
        reports.append(dict(model=name,users=len(values),**values[['NDCG@10','Recall@10']].mean().to_dict(),
                            empty_share=values.returned.eq(0).mean()))
        per_user.append(values.assign(model=name))
    return pd.DataFrame(reports).set_index('model'),pd.concat(per_user,ignore_index=True),variants
