"""Текстовые/ALS представления и i2i-поиск по схеме семинара 10."""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import re
import os
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

ENCODER = 'cointegrated/rubert-tiny2'
ENCODER_REVISION = 'e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae'
FEATURE_NAMES = ['dense_cosine', 'tfidf_cosine', 'als_cosine', 'audience_cosine_shrink',
                 'log_shared_users', 'title_jaccard', 'length_ratio',
                 'min_log_users', 'max_log_users', 'min_log_pagerank', 'max_log_pagerank']


def _encoder_path():
    cached = Path.home() / '.cache/huggingface/hub/models--cointegrated--rubert-tiny2/snapshots' / ENCODER_REVISION
    return str(cached) if (cached / 'model.safetensors').exists() else ENCODER


def encode_texts(texts, output, batch_size=64, max_length=96):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    path = _encoder_path()
    kwargs = {} if Path(path).exists() else {'revision': ENCODER_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
    model = AutoModel.from_pretrained(path, **kwargs)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model.to(device).eval()
    print(f'Encoder: {ENCODER}, device={device}, texts={len(texts):,}', flush=True)
    values = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    # Длинные тексты не вызывают бесконечных батчей: кодируется заголовок и начало статьи.
    start = perf_counter()
    with torch.inference_mode():
        for left in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[left:left + batch_size], padding=True, truncation=True,
                               max_length=max_length, return_tensors='pt')
            tokens = {k: v.to(device) for k, v in tokens.items()}
            embedded = model(**tokens).last_hidden_state[:, 0, :]
            values[left:left + batch_size] = torch.nn.functional.normalize(embedded, dim=1).cpu().numpy()
            if left == 0 or (left // batch_size + 1) % 200 == 0:
                print(f'Encoded {min(left + batch_size, len(texts)):,}/{len(texts):,}; {perf_counter()-start:.1f}s', flush=True)
    np.save(output, values)
    return values


def prepare_representations(catalog, history, output_dir, seed=42):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    ordered = catalog.sort_values('item_id').reset_index(drop=True).copy()
    ids = ordered['item_id'].astype(str).to_numpy()
    titles = ordered['title'].fillna('').str.replace(r'\s+', ' ', regex=True).str.strip().tolist()
    texts = (ordered['title'].fillna('') + '. ' + ordered['content'].fillna('').str.slice(0, 600)).str.replace(r'\s+', ' ', regex=True).str.strip().tolist()
    sha = hashlib.sha256()
    for item, text in zip(ids, texts):
        sha.update((item + '\0' + text + '\n').encode())
    hist_ordered = history.sort_values(['user_id', 'item_id'])
    sha.update(pd.util.hash_pandas_object(hist_ordered, index=False).to_numpy().tobytes())
    config = dict(version=1, seed=seed, encoder=ENCODER, revision=ENCODER_REVISION,
                  max_tokens=96, content_characters=600, tfidf_max_features=40000,
                  lexical_dimensions=64, als_factors=32, als_iterations=15, alpha=20., regularization=.1)
    fingerprint = hashlib.sha256((sha.hexdigest() + json.dumps(config, sort_keys=True)).encode()).hexdigest()
    state_path = output / 'representations.joblib'
    if state_path.exists():
        state = joblib.load(state_path)
        if state['fingerprint'] == fingerprint:
            print('Representations: loaded verified cache', flush=True)
            return state
    embedding_path = output / f'dense_{sha.hexdigest()[:16]}.npy'
    dense = np.load(embedding_path) if embedding_path.exists() else encode_texts(texts, embedding_path)
    print('TF-IDF and lexical SVD', flush=True)
    vectorizer = TfidfVectorizer(max_features=40000, min_df=3, max_df=.9, ngram_range=(1, 2),
                                 dtype=np.float32, sublinear_tf=True)
    tfidf = vectorizer.fit_transform(texts).tocsr()
    with threadpool_limits(limits=4):
        svd = TruncatedSVD(n_components=64, n_iter=5, random_state=seed)
        lexical = normalize(svd.fit_transform(tfidf)).astype(np.float32)
    item_to_idx = {v: i for i, v in enumerate(ids)}
    user_ids = np.sort(history.user_id.unique())
    user_to_idx = {v: i for i, v in enumerate(user_ids)}
    positives = history.loc[history.rating.eq(1)]
    matrix = sparse.csr_matrix((np.ones(len(positives), dtype=np.float32),
               (positives.user_id.map(user_to_idx).to_numpy(), positives.item_id.map(item_to_idx).to_numpy())),
               shape=(len(user_ids), len(ids)))
    from implicit.cpu.als import AlternatingLeastSquares
    print('Implicit ALS on history positives', matrix.shape, matrix.nnz, flush=True)
    als = AlternatingLeastSquares(factors=32, iterations=15, regularization=.1,
                                  alpha=20., random_state=seed, num_threads=4)
    with threadpool_limits(limits=1, user_api='blas'):
        als.fit(matrix, show_progress=False)
    factors = normalize(np.asarray(als.item_factors, dtype=np.float32))
    state = dict(fingerprint=fingerprint, config=config, ids=ids, item_to_idx=item_to_idx,
                 dense=dense, lexical=lexical, als=factors, tfidf=tfidf,
                 item_users=matrix.T.tocsr(), user_ids=user_ids,
                 title_words=[set(re.findall(r'\w+', t.lower())) for t in titles],
                 lengths=np.array([len(t) for t in texts], dtype=np.float32), titles=titles,
                 vectorizer=vectorizer, svd=svd,
                 catalog_size=len(ids), history_positives=matrix.nnz)
    joblib.dump(state, state_path, compress=0)
    pd.DataFrame({'item_index': np.arange(len(ids)), 'item_id': ids}).to_csv(output/'catalog_mapping.csv', index=False)
    return state


def retrieve_candidates(state, anchor_ids, output_dir, k=50, seed=42):
    import subprocess
    import sys
    output = Path(output_dir)
    anchors = np.array(sorted({state['item_to_idx'][str(i)] for i in anchor_ids}), dtype=np.int32)
    config = dict(fingerprint=state['fingerprint'], k=k, anchors=hashlib.sha256(anchors.tobytes()).hexdigest(),
                  hnsw_m=24, ef_construction=100, ef_search=128, seed=seed, worker_version=1)
    cache = output/'candidates.joblib'
    if cache.exists():
        old = joblib.load(cache)
        if old['config'] == config:
            print('Candidates: loaded verified cache', flush=True)
            return old['pairs'], old['sources']
    np.save(output/'hnsw_anchors.npy', anchors)
    rows = []; source_rows = []
    worker = Path(__file__).with_name('hnsw_worker.py')
    for name in ['dense', 'lexical', 'als']:
        np.save(output/f'{name}_hnsw_input.npy', state[name])
        # Отдельный интерпретатор исключает конфликт OpenMP PyTorch/implicit/FAISS.
        subprocess.run([sys.executable, str(worker), str(output.resolve()), name, str(k)], check=True)
        result = np.load(output/f'{name}_hnsw_result.npz')
        rows.append(pd.DataFrame({'a': result['a'], 'b': result['b'],
                                  'rrf': (1/(60+result['ranks'].astype(float))).astype(np.float32)}))
        source_rows.append(dict(source=name,indexed_items=int(result['indexed_items']),
                                query_anchors=int(result['query_anchors']),pairs=len(result['a']),
                                seconds=float(result['seconds'])))
    pairs = pd.concat(rows, ignore_index=True).groupby(['a','b'], sort=True).agg(
        source_rrf=('rrf','sum'), n_sources=('rrf','size')).reset_index()
    pairs['n_sources'] = pairs['n_sources'].astype('int8')
    assert not pairs.duplicated(['a','b']).any()
    assert not pairs.a.eq(pairs.b).any()
    sources = pd.DataFrame(source_rows)
    joblib.dump(dict(config=config, pairs=pairs, sources=sources), cache)
    return pairs, sources


def pair_features(state, a, b, batch_size=8000):
    a, b = np.asarray(a, dtype=np.int32), np.asarray(b, dtype=np.int32)
    result = np.empty((len(a), len(FEATURE_NAMES)), dtype=np.float32)
    item_users = state['item_users']
    counts = np.asarray(item_users.sum(axis=1)).ravel()
    words = state['title_words']; length = state['lengths']
    for left in range(0, len(a), batch_size):
        right = left + batch_size; x, y = a[left:right], b[left:right]
        shared = np.asarray(item_users[x].multiply(item_users[y]).sum(axis=1)).ravel()
        denominator = np.sqrt(counts[x]*counts[y])
        cf = np.divide(shared, denominator, out=np.zeros_like(shared), where=denominator>0)
        cf *= shared/(shared+10)
        title_jaccard = np.array([len(words[i]&words[j])/max(1,len(words[i]|words[j])) for i,j in zip(x,y)], dtype=np.float32)
        result[left:right] = np.column_stack([
            np.einsum('ij,ij->i', state['dense'][x], state['dense'][y]),
            np.asarray(state['tfidf'][x].multiply(state['tfidf'][y]).sum(axis=1)).ravel(),
            np.einsum('ij,ij->i', state['als'][x], state['als'][y]),
            cf, np.log1p(shared), title_jaccard,
            np.minimum(length[x],length[y])/np.maximum(1,np.maximum(length[x],length[y])),
            np.log1p(np.minimum(counts[x],counts[y])), np.log1p(np.maximum(counts[x],counts[y])),
            np.log1p(np.minimum(state['pagerank'][x], state['pagerank'][y])*len(counts)),
            np.log1p(np.maximum(state['pagerank'][x], state['pagerank'][y])*len(counts))])
    assert np.isfinite(result).all()
    return result


def add_graph_features(state, output_dir):
    """PageRank графа совместных позитивов — метод графовой части семинара 7."""
    output = Path(output_dir)
    path = output / 'graph_pagerank.joblib'
    config = dict(fingerprint=state['fingerprint'], max_neighbors=20, min_shared=2, alpha=.85)
    if path.exists():
        saved = joblib.load(path)
        if saved['config'] == config:
            state['pagerank'] = saved['pagerank'];state['graph_report'] = saved['report']
            return state
    print('PageRank on history co-positive graph', flush=True)
    users = state['item_users']
    graph = (users @ users.T).tocsr()
    graph.setdiag(0);graph.eliminate_zeros()
    graph.data[graph.data < 2] = 0;graph.eliminate_zeros()
    aa,bb,ww = [],[],[]
    for i in range(graph.shape[0]):
        start,end = graph.indptr[i:i+2]
        ids,weights = graph.indices[start:end],graph.data[start:end]
        order = np.lexsort((ids,-weights))[:20]
        aa.extend([i]*len(order));bb.extend(ids[order]);ww.extend(weights[order])
    graph = sparse.csr_matrix((np.array(ww,dtype=np.float32),(aa,bb)),shape=graph.shape)
    mass = np.asarray(graph.sum(axis=1)).ravel()
    transition = sparse.diags(np.divide(1.,mass,out=np.zeros_like(mass),where=mass>0)) @ graph
    n = graph.shape[0];rank = np.full(n,1/n,dtype=np.float64)
    for step in range(150):
        updated = .85*np.asarray(transition.T@rank).ravel() + (1-.85+.85*rank[mass==0].sum())/n
        if np.abs(updated-rank).sum()<1e-10:
            rank=updated;break
        rank=updated
    assert np.isclose(rank.sum(),1.) and (rank>=0).all()
    report=dict(vertices=n,edges=graph.nnz,nonempty_vertices=int((mass>0).sum()),iterations=step+1)
    joblib.dump(dict(config=config,pagerank=rank,report=report),path)
    state['pagerank']=rank;state['graph_report']=report
    return state
