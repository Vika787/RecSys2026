"""Изолированный HNSW: не загружает PyTorch/implicit в процесс FAISS."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
import faiss


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory');parser.add_argument('name');parser.add_argument('k',type=int)
    args=parser.parse_args();root=Path(args.directory)
    vectors=np.ascontiguousarray(np.load(root/f'{args.name}_hnsw_input.npy'),dtype=np.float32)
    anchors=np.load(root/'hnsw_anchors.npy')
    valid=np.flatnonzero(np.linalg.norm(vectors,axis=1)>1e-8).astype(np.int32)
    queries=anchors[np.linalg.norm(vectors[anchors],axis=1)>1e-8]
    faiss.omp_set_num_threads(1)
    index=faiss.IndexHNSWFlat(vectors.shape[1],24,faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction=100;index.hnsw.efSearch=128
    start=perf_counter();index.add(vectors[valid])
    print(f'{args.name}: index built in {perf_counter()-start:.1f}s',flush=True)
    faiss.omp_set_num_threads(4)
    _,found=index.search(vectors[queries],args.k+1)
    aa,bb,rr=[],[],[]
    for a,indices in zip(queries,found):
        real=valid[indices[indices>=0]];real=real[real!=a][:args.k]
        aa.extend([a]*len(real));bb.extend(real);rr.extend(range(1,len(real)+1))
    np.savez(root/f'{args.name}_hnsw_result.npz',a=np.array(aa,dtype=np.int32),b=np.array(bb,dtype=np.int32),
              ranks=np.array(rr,dtype=np.int16),indexed_items=len(valid),query_anchors=len(queries),seconds=perf_counter()-start)
    print(f'{args.name}: {len(aa):,} pairs, total {perf_counter()-start:.1f}s',flush=True)


if __name__=='__main__':main()
