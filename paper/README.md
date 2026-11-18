# Paper draft: RBF-Ret (markdown, tiếng Việt)

*Bắt đầu 11-13. Giai đoạn đầu viết markdown ở đây để tránh xung đột. Chuyển sang template ACL trên Overleaf khi nội dung đã ổn.*

**Mục tiêu bài.** Một retriever giữ được tính "simple-but-effective" của SubgraphRAG, tổng quát hoá ngang hoặc hơn REL-RAG, và chạy nhanh hơn SubgraphRAG. Phần kiến trúc phải cho thấy RBF khác SubgraphRAG và NBFNet, chứ không phải đưa nguyên NBFNet vào bài toán retrieval.

## Thứ tự viết và file

| Bước | File | Mục trong paper | Trạng thái |
|---|---|---|---|
| 0 | [00_contributions.md](00_contributions.md) | Xương sống lập luận: kế thừa / mới / bằng chứng / điểm yếu | v0 (11-15); mọi claim phải trỏ về đây |
| — | [WRITING_GUIDE.md](WRITING_GUIDE.md) | Quy ước ACL, phân bổ trang, thuật ngữ | v0 (11-15) |
| 1 | [01_method.md](01_method.md) | §3 Phương pháp | nháp v0, đủ ý; thiếu mệnh đề hình thức |
| 2 | [02_experiments.md](02_experiments.md) | §4 Thực nghiệm | nháp v0, bảng có số; nhiều TODO |
| — | (chưa có) | §2 Related work, §5 Phân tích, phụ lục tái hiện REL-RAG | |

## Quyết định cần chốt [CHỐT]

1. **Phương pháp chính có gồm φ không?**
   - QA hiện có dùng checkpoint không φ (`rbfnb_bge_wl_sparql2_s42`).
   - Bản có φ tốt hơn ở transfer và external, nhưng chưa có QA.
2. **Ranh giới phương pháp và tín hiệu train.** Đã chốt (11-15): phương pháp = lõi π + nb + mm (± φ); nhãn trail gold v2 và prior BGE là tín hiệu train (ablation cộng dần, bảng 2b / 2c). **Cấu hình chính của bảng benchmark giữ trọng số lớp dương (WL)** như mặc định, chỉ mô tả là chi tiết cài đặt (Cui et al., 2019), không phải đóng góp.
3. **Budget cho bảng QA chính:** 100 triple (như SubgraphRAG) hay 50 (như REL-RAG).
4. **Prompt cho bảng QA chính:** T0 (so retriever cho sạch) hay P2 ∪ P2h (số cao nhất, nhưng là đóng góp về prompting).
5. **Nhóm "tổ hợp mới":** định nghĩa 587 câu hay 597 câu; chạy lại mọi dòng trên cùng tập.

## Thí nghiệm còn thiếu, theo mức ưu tiên

| # | Việc | Phục vụ claim |
|---|---|---|
| 1 | Baseline kiểu NBFNet trong cùng khung: gộp sum, trạng thái vector + PNA (đã có "hop" và head MLP) | Novelty so với NBFNet |
| 2 | Đo latency gồm cả encoder BGE, hoặc claim tốc độ trên bản không BGE; ghi rõ GPU, báo p95 | "Nhanh hơn SubgraphRAG" |
| 3 | SubgraphRAG + T0 qua cùng judge, cùng server | Bảng QA |
| 4 | ≥ 3 seed cho các ô chính, kèm bootstrap CI | Mọi claim |
| 5 | Mệnh đề 1 viết hình thức (phân rã ⇒ bất biến với tổ hợp mới), độ đúng của nb và mm | Lý thuyết đối trọng với Theorem 3.1 của REL-RAG |
| 6 | Output của REL-RAG (tác giả hứa gửi) qua judge v1h | Bảng QA |

## Nguồn số liệu
- Retrieval: `BENCHMARK.md` §5–6, `docs/04_EXPERIMENT_LOG.md` EXP-39, 45, 46, 47.
- Lập luận, lợi và hại: `docs/13_RBF_LAP_LUAN_VA_HUONG_TIEP.md`.
- Chi phí: `rapl_faithful/runs/benchmark_{webqsp,cwq}.json`.
- QA: `docs/15_PROMPT_LAB.md` §4.2.
- Code: `retrieve/exp_qrdde/rbf.py`, `train_retriever.py`.
