Đây là xương sống về tư duy trình bày của bài, luồng story-telling mà tôi mong muốn:

# I. Introduction (abstract, related works)
1. Đầu tiên là bài toán giải quyết: KG-based question answering (và contribution tập trung chủ yếu ở phần graph retrieval)
2. Phương pháp baseline: Subgraphrag - phương pháp simple-but-effective, nhưng hạn chế về mặt tổng quát hóa. Một số phương pháp thì dùng đến LLM, phụ thuộc sức mạnh LLM lớn. Tốc độ chậm 
Phương pháp REL-RAG sử dụng cách tiếp cận biến đổi đồ thị linegraph transform -> Dùng model GNN + nhãn label do GPT label (cải thiện phần tổng quát hóa đáng kể cho SubGraphRAG nhưng lại làm mất đi tính simple, fast retrieve)
3. Có thể liệt kê thêm 1 số phương pháp như GNN-RAG (tại sao mạnh và yếu ở đâu)
Và tổng quát lại tính contribution của tôi sẽ là phương pháp graph retriever đơn giản hiệu quả mà không bị kém ở tính generalize

## My contributions:

1. A simple relation scorer (exclusive entity or positions information that affect the generalization):
"Two small MLPs that read the question and one relation, without entities, positions, or graph features, are enough to retrieve for multi-hop questions..."

2. Complete-path max-marginals:
This is where how we connect scored-relation together. 
"Score each triple by the best complete path through it, computed exactly by forward and backward max-product Bellman-Ford with two states per entity, in time linear in the subgraph..."

And a new defined golden label for training (instead of shortest-path based) -> And there is an paper that support for this new label (SynthKGQA which describe the way to generate this golden label, competeing with webqsp and cwq)

# II. Methods

The draft version now quite good but still long and not focus on the intuition (nguyên tắc chung) để người đọc hiểu core idea của bài, so this need to be modified with better inspired from other ACLs

The method need to be structured more logical and intuitive: đang dàn trải lan man ra quá nhiều phần: 
- 1 Path-Factorised Triple Scores (phần giải thích hơi dài (có lẽ sẽ cần figure để tường minh hơn))
- Proposition 1: cái này là gì tôi còn chưa hiểu
- 2 Step and Stop Factors: phần này có nên là 1 mục lớn trong method ?
- Question–relation matching: this is ok but need to ngắn hơn
- 3 Complete-Path Max-Marginals:
    - Max-product Bellman-Ford.
    - No immediate reversals. -> rename it
    - Several topic entities. 
    - Cost: should not be in method part
- 4 Training
    - Loss: bad organize for being here
