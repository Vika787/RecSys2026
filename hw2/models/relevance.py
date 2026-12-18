"""Автоматическая разметка и модель релевантности пар публикаций."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from .i2i import pair_features, FEATURE_NAMES

LABEL_RULE = dict(positive_dense=.75, positive_tfidf=.15, negative_dense=.45, negative_tfidf=.03)


def pseudo_labels(features):
    dense, lexical = features[:, 0], features[:, 1]
    result = np.full(len(features), -1, dtype=np.int8)
    result[(dense >= LABEL_RULE['positive_dense']) & (lexical >= LABEL_RULE['positive_tfidf'])] = 1
    result[(dense <= LABEL_RULE['negative_dense']) & (lexical <= LABEL_RULE['negative_tfidf'])] = 0
    return result


def make_labelled_pairs(state, candidates, output_dir, seed=42, n_anchors=2400):
    output = Path(output_dir)
    config = dict(fingerprint=state['fingerprint'], seed=seed, label_rule=LABEL_RULE,
                  n_anchors=n_anchors, feature_count=len(FEATURE_NAMES), retrieved_per_anchor=40, random_train_per_anchor=20)
    cache=output/'labelled_pairs.joblib'
    if cache.exists():
        saved=joblib.load(cache)
        if saved['config']==config:
            return saved['frame'], saved['features']
    rng=np.random.default_rng(seed)
    all_anchors=np.sort(candidates.a.unique())
    chosen=rng.permutation(all_anchors)[:min(n_anchors,len(all_anchors))]
    n_train=int(.6*len(chosen));n_val=int(.2*len(chosen))
    split_by_anchor={int(a): 'train' if j<n_train else 'validation' if j<n_train+n_val else 'pair_test'
                     for j,a in enumerate(chosen)}
    grouped={int(a): g.b.to_numpy() for a,g in candidates[candidates.a.isin(chosen)].groupby('a',sort=True)}
    rows=[]
    for a in sorted(split_by_anchor):
        b=grouped[a]
        b=rng.choice(b,min(40,len(b)),replace=False)
        rows.extend((a,int(i),split_by_anchor[a],'retrieval') for i in b)
        if split_by_anchor[a]=='train':
            forbidden=set(grouped[a]);forbidden.add(a)
            random_items=[]
            while len(random_items)<20:
                value=int(rng.integers(len(state['ids'])))
                if value not in forbidden:
                    random_items.append(value);forbidden.add(value)
            rows.extend((a,i,'train','random') for i in random_items)
    frame=pd.DataFrame(rows,columns=['a','b','split','origin'])
    # Пара и её обратная ориентация не могут оказаться в разных частях.
    frame['_lo']=np.minimum(frame.a,frame.b);frame['_hi']=np.maximum(frame.a,frame.b)
    frame=frame.drop_duplicates(['_lo','_hi']).drop(columns=['_lo','_hi']).reset_index(drop=True)
    features=pair_features(state,frame.a,frame.b)
    frame['label']=pseudo_labels(features)
    assert frame.groupby('a')['split'].nunique().max()==1
    joblib.dump(dict(config=config,frame=frame,features=features),cache)
    return frame,features


def classification_row(labels,scores,threshold):
    labels=np.asarray(labels);scores=np.asarray(scores)
    prediction=scores>=threshold
    both=len(np.unique(labels))==2
    return dict(pairs=len(labels), positives=int(labels.sum()),
        precision=precision_score(labels,prediction,zero_division=0),
        recall=recall_score(labels,prediction,zero_division=0),
        f1=f1_score(labels,prediction,zero_division=0),
        roc_auc=roc_auc_score(labels,scores) if both else np.nan,
        average_precision=average_precision_score(labels,scores) if both else np.nan)


def train_relevance(frame,features,output_dir,seed=42):
    output=Path(output_dir)
    known=frame.label.ge(0)
    train=np.flatnonzero(known & frame.split.eq('train'))
    valid=np.flatnonzero(known & frame.split.eq('validation'))
    if len(np.unique(frame.iloc[train].label))<2 or len(np.unique(frame.iloc[valid].label))<2:
        raise ValueError('Недостаточно двух классов; проверьте разметку и её покрытие')
    params=dict(iterations=500,depth=5,learning_rate=.05,loss_function='Logloss',eval_metric='Logloss',
                random_seed=seed,thread_count=4,l2_leaf_reg=5,allow_writing_files=False)
    model=CatBoostClassifier(**params)
    model.fit(features[train],frame.iloc[train].label,
              eval_set=(features[valid],frame.iloc[valid].label),early_stopping_rounds=50,verbose=False)
    scores=model.predict_proba(features)[:,1]
    # Порог выбирается на отложенных размеченных парах; пользовательский тест не используется.
    grid=np.unique(np.r_[np.linspace(.05,.95,19),.98,.99])
    y=frame.iloc[valid].label.to_numpy()
    curve=pd.DataFrame([dict(threshold=float(t),kept=int((scores[valid]>=t).sum()),
                             **classification_row(y,scores[valid],t)) for t in grid])
    eligible=curve[(curve.precision>=.9)&(curve.kept>=50)]
    choice=(eligible.sort_values(['recall','threshold'],ascending=[False,False]).iloc[0]
            if len(eligible) else curve.sort_values(['f1','threshold'],ascending=[False,False]).iloc[0])
    threshold=float(choice.threshold)
    model.save_model(str(output/'relevance_model.cbm'))
    metrics=pd.DataFrame([dict(split=s,**classification_row(
        frame.loc[known & frame.split.eq(s),'label'],scores[np.flatnonzero(known & frame.split.eq(s))],threshold))
        for s in ['train','validation','pair_test']])
    report=dict(params=params,threshold=threshold,target_precision=.9,
                target_precision_reached=bool(len(eligible)),label_rule=LABEL_RULE,
                best_iteration=int(model.get_best_iteration()),feature_names=FEATURE_NAMES)
    (output/'relevance_config.json').write_text(json.dumps(report,indent=2))
    result=frame.copy();result['relevance_score']=scores
    joblib.dump(result,output/'labelled_predictions.joblib')
    curve.to_csv(output/'threshold_search.csv',index=False)
    metrics.to_csv(output/'classification_metrics.csv',index=False)
    return model,report,metrics,curve,result


def score_candidates(state,candidates,model,output_dir):
    output=Path(output_dir)
    result=candidates.copy()
    values=np.empty(len(result),dtype=np.float32)
    for left in range(0,len(result),20000):
        part=result.iloc[left:left+20000]
        features=pair_features(state,part.a,part.b)
        values[left:left+len(part)]=model.predict_proba(features)[:,1]
        if left%400000==0:
            print(f'Relevance scores: {left:,}/{len(result):,}',flush=True)
    result['relevance_score']=values
    joblib.dump(result,output/'scored_candidates.joblib')
    return result


def labelled_filter_report(predictions,threshold):
    test=predictions[predictions.split.eq('pair_test') & predictions.label.ge(0)]
    rows=[]
    for name,part in [('До фильтра',test),('После фильтра',test[test.relevance_score>=threshold])]:
        rows.append(dict(stage=name,labelled_pairs=len(part),related_pairs=int(part.label.eq(1).sum()),
                         related_share=part.label.eq(1).mean() if len(part) else np.nan))
    return pd.DataFrame(rows).set_index('stage')
