# 4. Thực nghiệm

*Bản nháp v0 (11-13). Mọi số có nguồn ghi ngay dưới bảng. **[TODO]** là thí nghiệm còn thiếu; **[CHỐT]** là quyết định chưa chốt.*

Năm câu hỏi thực nghiệm (RQ):
- **RQ1:** RBF có giữ được độ chính xác in-distribution của SubgraphRAG không?
- **RQ2:** RBF có tổng quát hoá ngang hoặc hơn REL-RAG không?
- **RQ3:** RBF có nhanh hơn SubgraphRAG không?
- **RQ4:** Lợi ích retrieval có chuyển thành QA không?
- **RQ5:** Thành phần nào tạo ra tổng quát hoá, và có phải chỉ là NBFNet không?

---

## 4.1 Thiết lập

**Dữ liệu.**
- WebQSP (1,628 câu test) và CWQ (3,531 câu test), dùng subgraph của SubgraphRAG.
- Bốn setting retrieval:
  - WebQSP và CWQ in-distribution (ID);
  - **WebQSP → CWQ** (train WebQSP, test CWQ; compositional shift);
  - CWQ → WebQSP.
- Zero-shot ngoài domain (train WebQSP hoặc CWQ, không train lại):
  - GTSQA (1,622 câu, Wikidata);
  - GrailQA (728 câu);
  - MetaQA-3hop (14,118 câu).

**Metric retrieval.**
- ansR@k: tỉ lệ đáp án gold nằm trong top-k triple. k ∈ {50, 100, 200}.
- PathHit@k: trọn chain gold nằm trong top-k.
- Retrieval chấm trên tập câu có đáp án trong subgraph: 1,559 câu WebQSP, 2,848 câu CWQ.

**Metric QA.**
- Hit và Macro-F1. Chấm bằng **LLM judge** (GPT-4o-mini, `reason/llm_judge.py` v1h), giống cách tác giả REL-RAG chấm (họ xác nhận qua email 11-09). Kèm số match chuỗi.
- Reasoner: Llama-3.1-8B-Instruct, decode greedy.
- Toàn tập test: 1,628 / 3,531 / 3,531 câu.

**Baseline.**
- SubgraphRAG (checkpoint chính thức; bản tái hiện DDE).
- REL-RAG: tái hiện code-faithful và paper-faithful; checkpoint của tác giả khi có; RAPL chạy bằng code tác giả (`rapl_faithful/`).

**[TODO]**
- Báo mean ± std trên ≥ 3 seed cho các ô chính. Hiện tại: WebQSP 2 seed cho bản SP; bản RBF + φ có 4 seed ở transfer (EXP-46).
- Bootstrap CI cho mọi hiệu số chính.

---

## 4.2 Retrieval chính (RQ1, RQ2)

**Bảng 1. ansR@50 / @100 / @200 và PathHit@50.**
Nguồn: BENCHMARK §6.1 (`relrag/runs/bench/sparql_phase.md`). Mỗi khối dùng cùng tập câu.

| Phương pháp | Nhãn | WebQSP (ID) | CWQ (ID) | WebQSP → CWQ | CWQ → WebQSP |
|---|---|---|---|---|---|
| SubgraphRAG | SP | 90.4 / 94.4 / 96.9 · 84.1 | 86.2 / 91.4 / 95.3 · 67.4 | 70.0 / 79.6 / 87.7 · 44.8 | 82.2 / 88.2 / 92.9 · 77.3 |
| SubgraphRAG (DDE, tái hiện) | SPARQL v1 | 92.1 / 96.5 / 98.4 · 92.1 | — | 70.7 / 81.3 / 89.6 · 42.0 | — |
| REL-RAG code-faithful | GPT-4o + DeepSeek | 90.6 / 94.8 / 97.0 · 88.1 | — | 61.9 / 72.3 / 79.3 · 38.4 | — |
| REL-RAG code-faithful | SPARQL v2 | 90.4 / 95.1 / 97.5 · 89.6 | — | 57.8 / 67.9 / 76.7 · 37.3 | — |
| REL-RAG (checkpoint tác giả) | GPT-4o | — | 80.8 / 85.9 / 89.8 · 45.5 | (66.8 @50) | 90.9 / 95.8 / 97.7 · 89.7 |
| **RBF (lõi: π + nb + mm)** | SP | 91.4 / 95.2 / 98.0 · 85.6 | 90.5 / 94.1 / 96.8 · 71.2 | 87.1 / 92.1 / 96.0 · 62.7 | 87.2 / 90.9 / 95.0 · 83.6 |
| **RBF + BGE** | SPARQL v2 | 93.5 / 97.0 / 98.3 · 93.6 | 95.1 / 97.3 / 98.7 · 85.7 | 90.3 / 94.6 / 96.6 · 64.0 | 91.6 / 94.9 / 97.3 · 90.4 |
| RBF + BGE + φ | SPARQL v2 | 94.6 @50 | 94.2 @50 · 84.0 | 91.4 @50 · 67.9 | 92.1 @50 · 90.2 |

Dòng φ lấy từ EXP-46, seed 42. **[TODO]** Chạy đủ @100/@200 cho dòng này bằng cùng script bảng.

**Nhận xét để viết:**
- **ID (RQ1):**
  - Với cùng nhãn SP, lõi RBF ≥ SubgraphRAG ở cả hai tập (+1.0 WebQSP, +4.3 CWQ @50).
  - Thêm tín hiệu train (nhãn SPARQL v2, prior BGE) thì dẫn ở mọi cột.
  - Lưu ý công bằng: DDE cũng được lợi từ nhãn SPARQL (90.4 → 92.1). Nên **so cùng nhãn** là phép so chính, nhãn SPARQL là ablation.
- **Transfer WebQSP → CWQ (RQ2):**
  - Lõi RBF hơn SubgraphRAG **+17.1** và hơn REL-RAG **+25.2** ở @50.
  - **RBF@50 (87.1–91.4) > SubgraphRAG@200 (87.7).**
  - REL-RAG transfer kém nhất, và còn kém hơn khi đổi sang nhãn SPARQL.
- **CWQ → WebQSP:** checkpoint tác giả REL-RAG (90.9) hơn lõi RBF nhãn SP (87.2). Chỉ bản có tín hiệu train (91.6–92.1) mới vượt. Đây là điểm yếu phải viết thẳng.

**[TODO]** Hình Pareto: ansR@50 transfer (trục y) theo latency (trục x) cho SubgraphRAG, REL-RAG, RBF.

## 4.3 Tổng quát hoá (RQ2)

**Bảng 2. Nhóm "tổ hợp mới" của CWQ** (train WebQSP; câu 2 bước, mọi relation đã thấy nhưng chain chưa thấy trong nhãn train), ansR@50.

| | SubgraphRAG (DDE) | RBF | RBF + φ |
|---|---|---|---|
| Tổ hợp mới (597 câu) | 61.1 | 87.4 | 89.9 |

- Nguồn: EXP-45 và EXP-46.
- Docs/13 dùng định nghĩa cũ (587 câu): DDE 49.2, RBF 85.7.
- Chẩn đoán gốc (docs/13 §1.1): SubgraphRAG đạt 66.0 trên tổ hợp đã thấy, 49.2 trên tổ hợp mới, 88.5 khi train trên CWQ. Vậy lỗi transfer là lỗi *tổ hợp*, không phải lỗi độ dài.
- **[CHỐT]** Thống nhất một định nghĩa nhóm (587 hay 597 câu) và chạy lại mọi dòng trên cùng tập.

**Bảng 2b. Kiến trúc × prior BGE, cùng nhãn SPARQL v2, cùng seed 42**, train WebQSP. ansR@50 · PathHit@50.
Nguồn: EXP-41 (MLP), EXP-52 (RBF), EXP-53 (DDE, `runs/dde_v2_webqsp`); chấm lại cả 5 dòng bằng `retrieve/eval.py --subset true` và cùng script nhóm tổ hợp mới (11-14).

| Kiến trúc | Prior quan hệ | WebQSP (ID) | WebQSP → CWQ | Tổ hợp mới (597) | Relation chưa thấy (745) |
|---|---|---|---|---|---|
| SubgraphRAG (DDE + MLP theo triple) | — | 92.3 · 92.5 | 72.8 · 46.7 | 57.4 | 52.2 |
| MLP theo triple (DDE + kênh điểm relation) | cosine GTE | **94.8** · 94.3 | 79.1 · 51.8 | 65.0 | 63.3 |
| MLP theo triple (DDE + kênh điểm relation) | BGE | 94.1 · **95.4** | 79.1 · 52.5 | 66.1 | 64.6 |
| **RBF** | cosine GTE | 93.0 · 92.4 | 87.3 · **65.9** | 84.5 | 80.5 |
| **RBF** | BGE | 93.0 · 92.7 | **90.3** · 62.5 | **87.7** | **87.4** |

**Nhận xét để viết (lập luận chính cho đóng góp kiến trúc):**
- **Kiến trúc là nguồn của tổng quát hoá.** Không dùng BGE, đổi MLP sang RBF: transfer +8.2, tổ hợp mới **+19.5**, relation chưa thấy +17.2, PathHit transfer +14.1.
- **BGE chỉ có ích khi đi qua nhân tử relation.** Trên MLP: Δ 0.0 transfer, +1.1 tổ hợp mới. Trên RBF: +3.0 và +3.2. Nghĩa là không thể đóng khoảng cách bằng cách gắn BGE vào một retriever MLP.
- **Đổi lại, ID thấp hơn MLP 1–2 điểm** (MLP nhìn entity và DDE). Viết thẳng: RBF đổi một chút ID lấy +8–11 transfer.
- Dòng MLP mạnh hơn SubgraphRAG gốc ở ID (94.8 so với 92.3 cùng nhãn v2), nên đây là đối chứng chặt, không phải baseline yếu.
- So với SubgraphRAG gốc cùng nhãn v2: RBF transfer +14.5, tổ hợp mới **+27.1**, relation chưa thấy +28.3; ID +0.7.
- **[TODO]** Lặp bảng này ở setting train CWQ và thêm 2 seed.

**Bảng 2c. Nhãn × kiến trúc**, train WebQSP, seed 42, ansR@50: WebQSP (ID) / WebQSP → CWQ. Không prior BGE, trừ dòng cuối.
Nguồn: BENCHMARK §6.1 (SP), EXP-40 (REL-RAG), EXP-41 (MLP), EXP-52 (RBF), EXP-53 (DDE + v2).

| Kiến trúc | Nhãn SP (hoặc nhãn gốc của phương pháp) | Nhãn trail gold v2 | Δ nhãn (ID / transfer) |
|---|---|---|---|
| SubgraphRAG (DDE + MLP theo triple) | 90.4 / 70.0 | 92.3 / 72.8 | +1.9 / +2.8 |
| MLP theo triple (DDE + kênh điểm relation) | 91.9 / 73.9 | **94.8** / 79.1 | +2.9 / +5.2 |
| REL-RAG (line graph, code-faithful) | 90.6 / 61.9 (nhãn GPT-4o + DeepSeek) | 90.4 / 57.8 | −0.2 / **−4.1** |
| **RBF** | 91.4 / **87.1** | 93.0 / **87.3** | +1.6 / +0.2 |
| RBF + BGE (cấu hình chính) | — | 93.0 / **90.3** | |

**Nhận xét để viết (lập luận cho phần nhãn):**
- **Nhãn sạch sửa in-distribution.** Mọi bộ chấm triple tăng 1.6–2.9 ở WebQSP khi đổi SP sang trail gold. Khớp với Cattaneo et al. trên Wikidata.
- **Nhãn sạch không sửa transfer.** RBF +0.2, DDE +2.8. MLP tăng +5.2 nhưng vẫn kém RBF 8.2. REL-RAG còn *giảm* 4.1: nhãn v2 của WebQSP gần như toàn chain 1 hop, decoder học đi ngắn hơn (EXP-40).
- **Ở cùng nhãn, RBF tốt nhất về transfer dưới cả hai loại nhãn:** hơn baseline mạnh nhất +13.2 (nhãn SP, so với MLP 73.9) và +8.2 (nhãn v2). So với SubgraphRAG gốc cùng nhãn v2: +14.5. So với REL-RAG cùng nhãn v2: +29.5.
- **Ở ID, RBF không tốt nhất dưới nhãn v2:** MLP nhìn entity hơn 1.8 điểm. Viết thẳng, giải thích bằng cơ chế ở §4.7 (π không nhìn entity).
- → Kết luận cho bài: *nhãn và kiến trúc sửa hai vấn đề khác nhau*. Đây là lý do bảng chính so **cùng nhãn**, và nhãn v2 là ablation chứ không phải đóng góp chính.
- **Nhãn tăng transfer ở đâu (tách theo nhóm câu CWQ, ansR@50):** phần tăng của nhãn nằm hết ở các chain đã thấy trong train. Ở nhóm tổ hợp mới, nhãn không giúp, thậm chí làm DDE giảm.

  | Bộ chấm | Nhãn | Chain đã thấy (1,349) | Tổ hợp mới (597) | Relation chưa thấy (745) |
  |---|---|---|---|---|
  | SubgraphRAG (DDE) | SP | 80.8 | 61.1 | 58.5 |
  | SubgraphRAG (DDE) | v2 | 89.3 (+8.5) | 57.4 (**−3.7**) | 52.2 (−6.3) |
  | MLP theo triple | v2 | 93.3 | 65.0 | 63.3 |
  | **RBF** | v2 | **93.8** | **84.5** | **80.5** |

  - Ở chain đã thấy, ba bộ chấm gần ngang nhau dưới nhãn v2 (89.3–93.8). Khoảng cách nằm hết ở hai nhóm cần tổng quát hoá: RBF hơn DDE 27.1 và 28.3 điểm.
  - Cách đọc: nhãn sạch giúp bộ chấm theo triple nhớ đúng hơn các chain có trong train, nên nó càng khớp vào tổ hợp đã thấy. Kiến trúc mới là thứ chuyển được sang chain mới. Đây là bằng chứng trực tiếp nhất cho câu "nhãn và kiến trúc sửa hai vấn đề khác nhau".
  - Số liệu: `novel_group.py`, seed 42, một seed. DDE + SP là `runs/webqsp_dde` (BENCHMARK §6.1).

**Bảng 3. Zero-shot ngoài domain**, ansR@50 / @200, train WebQSP. Nguồn: EXP-47.

| Tập | SubgraphRAG (DDE) | RBF + BGE (v2) | RBF + BGE + φ (v2) |
|---|---|---|---|
| GTSQA (1,622) | 35.4 / 48.0 | 52.1 / 65.0 | **67.7 / 78.6** |
| GrailQA (728) | 40.3 / 54.4 | 63.3 / 76.0 | **67.6 / 79.7** |
| MetaQA-3hop (14,118) | 21.5 / 51.8 | 46.4 / 70.0 | **49.9 / 70.2** |

- Theo số hop (GTSQA, ansR@50): RBF + φ gần như phẳng (63 → 70 → 68 → 70), trong khi DDE giảm từ 44 xuống 20.
- REL-RAG: GrailQA 42.7 (EXP-39). Chưa chạy được trên GTSQA (line graph quá lớn) và MetaQA (tự dừng ở 9.6 triple/câu).
- **[TODO]** Thêm REL-RAG cho GTSQA nếu dựng được line graph. Nếu không, ghi rõ trong bài là không chạy được và vì sao.

## 4.4 Hiệu năng (RQ3)

**Bảng 4. Chi phí mỗi câu, median ms**, 199 câu test ngẫu nhiên (seed 0), chạy từng câu một trên GPU.
Nguồn: `rapl_faithful/p5_benchmark.py`, `p5b_benchmark_mlp.py` → `rapl_faithful/runs/benchmark_{webqsp,cwq}.json`.

| | Tham số | WebQSP | CWQ |
|---|---|---|---|
| Nạp input lên GPU (chung cho SubgraphRAG và RBF) | — | 13.1 | 20.9 |
| SubgraphRAG MLP (DDE + MLP) | 4.22M | 7.9 | 9.5 |
| **RBF** | **0.85M** | **4.5** | **4.8** |
| RBF + φ | 1.64M | 4.7 | 4.9 |
| REL-RAG: dựng line graph (CPU) | — | 507 | 599 |
| REL-RAG: nạp line graph đã lưu (từ RAM / từ đĩa) | — | 59 / 157 | 72 / 166 |
| REL-RAG: GCN forward (2 lớp, hai chiều) | 6.03M | 39 | 48 |
| REL-RAG: decode | — | 510 | 649 |

Line graph REL-RAG: median 147k cạnh và 59 MB mỗi câu (WebQSP).

**Đọc bảng:**
- Phần chấm điểm của RBF nhanh hơn SubgraphRAG **1.75× (WebQSP) và 2.0× (CWQ)**, với số tham số ít hơn 5×.
- Tính cả phần nạp input dùng chung: 17.6 ms so với 21.0 ms (WebQSP), tức nhanh hơn khoảng 1.2×.
- So với REL-RAG ở điều kiện tốt nhất của nó (line graph lưu sẵn trong RAM: nạp + forward + decode, khoảng 600 ms), RBF nhanh hơn khoảng **130×**.

**[TODO, bắt buộc trước khi claim "nhanh hơn SubgraphRAG"]**
1. Cấu hình RBF trong bảng *có* prior BGE. Thời gian chạy encoder BGE-M3 để tính b(q, r) (`relscore_bge.py`) **chưa được tính vào**. Phải đo, hoặc dùng bản không BGE cho claim tốc độ.
2. Ghi rõ GPU (local 1080 Ti?) và phiên bản phần mềm; báo cả p95.
3. Thêm thông lượng khi chạy theo batch, nếu muốn claim mạnh hơn.

## 4.5 QA end-to-end (RQ4)

**Bảng 5. Hit / F1, chấm bằng judge GPT-4o-mini v1h.**
Thiết lập: Llama-3.1-8B-Instruct fp16, context top-100 của RBF + BGE (v2), không φ. Nguồn: `docs/15_PROMPT_LAB.md` §4.2.

| | Lần gọi LLM | WebQSP | CWQ | WebQSP → CWQ |
|---|---|---|---|---|
| REL-RAG Ours(P), Llama-8B, 50 triple (số trong paper) | 1 | 88.8 / 77.3 | 67.2 / 56.8 | 67.5 / 57.0† |
| RBF + T0 (prompt triple gốc của SubgraphRAG) | 1 | 88.2 / 74.7 | 64.0 / 54.9 | 61.3 / 52.3 |
| RBF + P2h (path + ứng viên + other facts) | 1 | 89.4 / 74.4 | 66.8 / 57.8 | 63.4 / 54.4 |
| RBF + P2 ∪ P2h | 2 | **92.4 / 77.0** | **73.6 / 60.5** | **70.8 / 56.4** |

† Số REL-RAG ở WebQSP → CWQ là reader GPT-4o-mini, 500 triple (Table 2 của paper). Paper không có số Llama cho setting này.

**[TODO]**
1. **SubgraphRAG + T0 qua cùng judge**, trên cùng server. Đây là baseline QA bắt buộc; hiện chỉ có số match chuỗi.
2. REL-RAG chạy lại (checkpoint tác giả) qua cùng reasoner và judge. Tác giả hứa gửi output retriever; khi có thì chấm bằng v1h.
3. **[CHỐT]** Bảng chính đặt ở 100 triple (như SubgraphRAG) hay 50 (như REL-RAG)? Hiện RBF dùng 100, REL-RAG dùng 50.
4. **[CHỐT]** P2 ∪ P2h là đóng góp về prompting, không phải retriever. Nên để bảng chính là T0 để so retriever cho sạch, và P2 ∪ P2h là "+ prompting có cấu trúc path" ở bảng riêng.

## 4.6 Ablation (RQ5)

**Bảng 6. Cơ chế**, train WebQSP, ansR@50: WebQSP / WebQSP → CWQ / nhóm tổ hợp mới.

| Biến thể | WebQSP | WebQSP → CWQ | Tổ hợp mới | Nguồn |
|---|---|---|---|---|
| RBF không nb, không mm | 89.4 | 82.1 | — | BENCHMARK §5 |
| + nb | 89.6 | 81.8 | — | §5 |
| + nb + mm (lõi, nhãn SP) | 91.4 | 87.1 | — | §5 |
| + nhãn SPARQL v2 | 93.0 | 87.3 | 84.5 | EXP-52 |
| + prior BGE (cấu hình chính) | 93.0 | 90.3 | 87.7 | EXP-46 / EXP-52 |
| + φ (train chung) | 94.6 | 91.4 | 89.4–91.2 | EXP-46 |
| **π biết vị trí bước ("hop")**, gần với tham số theo lớp của NBFNet | 94.5 | 87.8 | **82.7** | EXP-46 |
| **head MLP trên đặc trưng đường đi** (`rbfmlp_nb`), gần với head của NBFNet | val 91.5 | — | **51.2** (head đường đi: 80.8) | §5 |
| Listwise loss (kiểu ParallaxRAG) | 88.3 | 78.8 | 71.3 | EXP-46 |
| Bỏ lex khỏi π | 93.7 | 92.0 | — | EXP-45 |
| **[TODO]** gộp bằng sum thay vì max | | | | |
| **[TODO]** trạng thái vector + PNA (NBFNet đầy đủ, cùng khung) | | | | |

Đây là bảng trả lời "không phải NBFNet". Hai dòng in đậm đã có số cho thấy hai lựa chọn kiểu NBFNet làm *hỏng* tổng quát hoá tổ hợp. Hai dòng TODO hoàn thiện lập luận.

## 4.7 Phân tích và giới hạn (nháp ý)

- π không nhìn entity, nên các chain song song cùng mẫu relation có điểm bằng nhau. Câu 1 bước kém DDE trước khi có mm.
- Max-product giữ một walk tốt nhất mỗi node, nên không cộng dồn được bằng chứng từ nhiều đường yếu.
- Câu nhiều anchor chỉ được xử lý bằng hợp + giao mềm.
- Phương sai giữa các seed ở transfer: 2.7 điểm với bản SP; bản φ ổn định hơn.
- Trần QA do dữ liệu (docs/13 §6): 19.3% câu CWQ không có đáp án trong subgraph; khoảng 8% câu cần ràng buộc literal mà KG không có. Ngay cả với chain gold hoàn hảo, QA CWQ cũng chỉ khoảng ngang REL-RAG.
