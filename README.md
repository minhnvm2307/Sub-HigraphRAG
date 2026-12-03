# RBF: compositional triple retrieval for KGQA

Code of the paper *Beyond Seen Paths: Compositional Triple Retrieval for Knowledge Graph Question Answering*.

RBF (relation-factorised Bellman-Ford) is a triple retriever for knowledge-graph question answering:

- **Factors.** Two small MLPs read only the question and one relation. They give a step factor π and a stop factor φ (1.64M parameters).
- **Triple score.** Each triple receives its *complete-path max-marginal*: the score of the best complete reasoning path through it. Forward and backward max-product Bellman-Ford compute it exactly.
- **Labels.** Training labels are grounded from the gold SPARQL queries.

The baselines in this repository:

- SubgraphRAG: `--feat dde`;
- REL-RAG: `relrag/`.

Evaluation covers WebQSP, CWQ, and zero-shot transfer to GTSQA, GrailQA and MetaQA-3hop.

```
retrieve/
  emb.py, sp_labels.py          GTE-large embeddings and shortest-path labels of SubgraphRAG's subgraphs
  rbf/prepare_full.py           compact question records (uses relrag/make_memmap.py memmaps)
  rbf/labels.py                 gold-query (SPARQL) labels v1 / v2 and the gold-query evaluation targets
  train_bge_m3_lora.py, bge_ft/ BGE-M3 relation encoder (LoRA): question-relation similarity
  rbf/relscore_bge.py           its similarity scores per question and relation
  rbf/rbf.py                    the model: step / stop factors, max-product Bellman-Ford, complete-path max-marginals
  rbf/train_retriever.py        training of RBF and of the SubgraphRAG baseline (--feat dde)
  rbf/infer.py                  top-500 triples of every test question
  rbf/abl_sum_product.py        sum- vs max-product ablation (test time)
  rbf/ext_data.py               GTSQA, GrailQA, MetaQA-3hop test sets; rbf/analysis/external/eval_external.py scores them
  eval.py                       retrieval metrics
relrag/                         REL-RAG: reproduction, the authors' checkpoints, the authors' released outputs
reason/
  qa.py                         LLM reader (T0 / P2 / P2h prompts), Hit and Macro-F1
  llm_judge.py                  LLM-judge scoring
  preprocess/build_gtsqa_labels.py   GTSQA labels
gtsqa_rbf_v2/                   GTSQA training notebook (paper configuration on the GTSQA training split)
paper/                          paper sources; paper/tables/*.py build the paper tables (outputs in paper/tables/out),
                                paper/figs/make_*.py the figures
docs/                           experiment log (Vietnamese)
```

## Pipeline (WebQSP; same with `--dataset cwq`)

```bash
cd retrieve
python emb.py -d webqsp && python sp_labels.py -d webqsp
cd ../relrag && python make_memmap.py --dataset webqsp && python prepare_data.py
cd ../retrieve/rbf
python prepare_full.py --dataset webqsp
for s in train val test; do python labels.py --dataset webqsp --split $s --version v2; done

# question-relation similarity: BGE-M3 + LoRA, trained on WebQSP train only, used for every dataset
cd .. && python build_relation_finetune_dataset.py --data-root data_files \
    --output-dir data_files/bge_ft/webqsp_entity_disjoint --dataset webqsp --source-split train --relation-format split --seed 42
python train_bge_m3_lora.py --config configs/bge_ft/v1_dense_entity_disjoint.json
cd rbf && python relscore_bge.py --make_inputs data/bge/relq
python relscore_bge.py --adapter ../data_files/bge_ft/runs/v1_dense_entity_disjoint/final --inputs data/bge/relq --out data/bge/scores_ft

# Ours
python train_retriever.py --dataset webqsp --feat rbfonly --labels v2 --pos_weight effective_num --rel_prior bge --stop \
    --out runs/abl_bce_stop_scratch_webqsp
python infer.py --run abl_bce_stop_scratch_webqsp --dataset cwq
cd .. && python eval.py -d cwq -p Ours=rbf/runs/abl_bce_stop_scratch_webqsp/pred_cwq_base.pth --subset true
cd .. && python paper/tables/main_table.py && cd retrieve

# GTSQA / GrailQA / MetaQA-3hop (data_ext/<name>/test.pkl from rbf/ext_data.py). GTSQA relation names are read without
# their Wikidata id suffix ('educated at (P69)' -> 'educated at'), as in the GTSQA notebook.
cd rbf && python relscore_bge.py --make_inputs data/bge/relq_ext --datasets gtsqa grailqa_paper metaqa3
python relscore_bge.py --adapter ../data_files/bge_ft/runs/v1_dense_entity_disjoint/final --inputs data/bge/relq_ext --out data/bge/scores_ft
python infer.py --run gtsqa_rbf_v2_local --dataset gtsqa --top_k 200     # gtsqa_rbf_v2_local/best.pt = notebook checkpoint
python infer.py --run abl_bce_stop_scratch_webqsp --dataset gtsqa
cd analysis/external && python eval_external.py && cd ../../..

# question answering (OpenAI-compatible server, e.g. vLLM with meta-llama/Llama-3.1-8B-Instruct)
cd ../reason
python qa.py run --dataset webqsp --retrieval ../retrieve/rbf/runs/<run>/pred_webqsp_base.pth --prompt P2h \
    --url http://localhost:8000/v1 --max_tokens 4000 --out results/P2h_webqsp.jsonl
python llm_judge.py results/P2h_webqsp.jsonl --model gpt-4o-mini
```

Paths are relative to the repository root. Set `SGRAG_ROOT` to override the root.
