# Tài liệu nghiên cứu

**Đề tài:** RBF, retriever cho KGQA tổng quát hoá theo tổ hợp relation.
**Paper:** `paper/main_acl.tex`.
**Baseline:** SubgraphRAG và REL-RAG.
*Cập nhật: 2026-11-19 (đã dọn, chỉ giữ RBF).*

| File | Nội dung |
|---|---|
| [`00_RESEARCH_GOAL.md`](00_RESEARCH_GOAL.md) | Bối cảnh và câu hỏi nghiên cứu |
| [`03_EVALUATION_PROTOCOL.md`](03_EVALUATION_PROTOCOL.md) | Dataset, metric, budget, transfer |
| [`04_EXPERIMENT_LOG.md`](04_EXPERIMENT_LOG.md) | Nhật ký thí nghiệm. Các EXP cũ còn nhắc tới code đã xoá (RT, WL, ADR/AER, QR-DDE, prompt_lab): code đó nằm trong git history |
| [`qa_prompt_examples.md`](qa_prompt_examples.md) | Ví dụ prompt T0 / P2 / P2h và prompt của REL-RAG |
| [`papers/`](papers/) | Paper REL-RAG |

Pipeline và cấu trúc code: xem `README.md` ở thư mục gốc.
Thư mục code retrieval đã đổi tên từ `retrieve/exp_qrdde` thành `retrieve/rbf`; prior BGE nằm ở `retrieve/rbf/data/bge`.
