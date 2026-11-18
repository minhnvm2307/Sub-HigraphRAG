"""float16 memmaps of SubgraphRAG's GTE embeddings, read by dataset.MemmapEmbeddings (REL-RAG) and by the RBF records of
retrieve/rbf/prepare_full.py (WebQSP all splits, CWQ test). Per split: q.npy [n_q, 1024], ent.npy / rel.npy (the
per-question entity / relation embeddings concatenated in question order) and index.pkl = {id: (q row, ent start,
n ent, rel start, n rel)}. Reading the memmaps keeps memory in the reclaimable page cache.
  python make_memmap.py --dataset webqsp            (all splits)     python make_memmap.py --dataset cwq --splits test
"""
import argparse, os, pickle
import numpy as np
import torch
from tqdm import tqdm

ROOT = os.environ.get('SGRAG_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))


def build(src, out):
    emb = torch.load(src, map_location='cpu', mmap=True, weights_only=False)
    ids = list(emb)
    n_ent = [len(emb[i]['entity_embs']) for i in ids]
    n_rel = [len(emb[i]['relation_embs']) for i in ids]
    os.makedirs(out, exist_ok=True)
    q = np.lib.format.open_memmap(f'{out}/q.npy', mode='w+', dtype=np.float16, shape=(len(ids), 1024))
    ent = np.lib.format.open_memmap(f'{out}/ent.npy', mode='w+', dtype=np.float16, shape=(sum(n_ent), 1024))
    rel = np.lib.format.open_memmap(f'{out}/rel.npy', mode='w+', dtype=np.float16, shape=(sum(n_rel), 1024))
    index, e0, r0 = {}, 0, 0
    for k, i in enumerate(tqdm(ids, desc=os.path.basename(out))):
        v = emb[i]
        q[k] = v['q_emb'].reshape(-1).half().numpy()
        if n_ent[k]:
            ent[e0:e0 + n_ent[k]] = v['entity_embs'].half().numpy()
        if n_rel[k]:
            rel[r0:r0 + n_rel[k]] = v['relation_embs'].half().numpy()
        index[i] = (k, e0, n_ent[k], r0, n_rel[k])
        e0 += n_ent[k]; r0 += n_rel[k]
    q.flush(); ent.flush(); rel.flush()
    pickle.dump(index, open(f'{out}/index.pkl', 'wb'))
    print(f'{len(ids)} questions -> {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dataset', default='webqsp', choices=['webqsp', 'cwq'])
    ap.add_argument('--splits', default='train,val,test')
    ap.add_argument('--out_root', default=None, help='default: relrag/data/emb_memmap (WebQSP), relrag/data/cwq/emb_memmap (CWQ)')
    a = ap.parse_args()
    out_root = a.out_root or (f'{ROOT}/relrag/data/emb_memmap' if a.dataset == 'webqsp' else f'{ROOT}/relrag/data/{a.dataset}/emb_memmap')
    for split in a.splits.split(','):
        build(f'{ROOT}/retrieve/data_files/{a.dataset}/emb/gte-large-en-v1.5/{split}.pth', f'{out_root}/{split}')


if __name__ == '__main__':
    main()
