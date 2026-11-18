# 0. Bản đồ đóng góp: kế thừa gì, mới gì, chứng minh tới đâu

*11-15. File này là "xương sống lập luận" của bài. Mọi câu claim trong Intro / Abstract / Conclusion phải trỏ về một dòng ở đây. Nhãn trạng thái:*
- **[HÌNH THỨC]** chứng minh được bằng toán hoặc kiểm tra chính xác (brute force);
- **[ĐỐI CHỨNG]** có thí nghiệm đối chứng cùng nhãn, cùng seed, chỉ đổi đúng một yếu tố;
- **[1 SEED]** có số nhưng mới một seed, cần thêm seed hoặc CI trước khi nộp;
- **[THIẾU]** chưa có bằng chứng; hoặc chạy thêm, hoặc bỏ claim;
- **[KIỂM TRA]** chi tiết về paper khác mà mình nhớ, phải đọc lại bản gốc trước khi viết vào bài.

---

## 0.1 Đóng góp trong một câu

> Lỗi transfer của retriever KGQA là lỗi **tổng quát hoá tổ hợp**. Một bộ chấm đường đi có nhân tử **không phụ thuộc bước, không phụ thuộc lịch sử**, suy luận **max-product chính xác**, sửa được lỗi đó mà vẫn giữ giao diện, độ đơn giản và tốc độ của SubgraphRAG. Nhãn trail gold từ SPARQL sửa một vấn đề *khác* (nhiễu giám sát in-distribution). Hai thứ trực giao nhau, và RBF tốt nhất về transfer dưới cả hai loại nhãn.

Bài **không** claim phát minh ra Bellman-Ford trên đồ thị, nửa vành Viterbi hay điểm đường đi bằng tích các trọng số relation. Cả ba đều đã có trước (§0.3). Cái mới là **nguyên lý thiết kế**, cùng bằng chứng rằng mỗi lần nới nguyên lý đó (theo cách các mô hình trước làm) đều phá tổng quát hoá tổ hợp.

---

## 0.2 Bảng bản đồ

### A. Kiến trúc

| Thành phần | Nguồn gốc | Claim của mình | Bằng chứng | Trạng thái |
|---|---|---|---|---|
| Subgraph, embedding GTE, đầu ra top-k triple, reasoner | **Kế thừa** SubgraphRAG (Li et al., ICLR'25) | Giữ nguyên để so sánh sạch, dùng lại được prompt | — | — |
| Điểm đường đi = tích trọng số theo relation | **Kế thừa**: PRA (Lao & Cohen, 2010), Neural LP (Yang et al., 2017), DRUM (Sadeghian et al., 2019), TransferNet (Shi et al., 2021) | Không claim | — | — |
| Lan truyền kiểu Bellman-Ford trên KG | **Kế thừa** NBFNet (Zhu et al., 2021); nửa vành: Goodman (1999) | Không claim | — | — |
| **π(r \| q) không phụ thuộc bước** | **Mới so với** Neural LP / DRUM / TransferNet / NSM / NBFNet: tất cả có tham số hoặc attention *riêng từng bước* [KIỂM TRA TransferNet, NSM] | Nhân tử dùng chung cho mọi bước là điều kiện cần để tổ hợp mới được chấm đúng | Ablation "hop" (chỉ thêm 1 bit vị trí bước): tổ hợp mới 87.7 → **82.7**, relation chưa thấy 87.4 → 78.9, transfer 90.3 → 87.8, trong khi chain đã thấy *tăng* 93.6 → 96.2 (EXP-46) | [ĐỐI CHỨNG] [1 SEED] |
| **π không phụ thuộc lịch sử** (relation trước) | **Mới so với** SR (Zhang et al., ACL'22): chọn relation theo câu hỏi *và các relation đã chọn*, beam search | Không có tham số gắn với cặp (rᵢ, rᵢ₊₁), nên không học thuộc cặp | Gián tiếp: SubgraphRAG/MLP học thuộc cặp (đã thấy 80.8–93.3, mới 61.1–65.0); RBF (mới 84.5–87.7). **[THIẾU]** baseline "π có lịch sử" trong cùng khung | [THIẾU] một phần |
| **Không có head trên biểu diễn**: điểm = log-xác suất walk | **Mới so với** NBFNet (MLP trên h_v) và SubgraphRAG (MLP trên triple) | Mọi head nhìn được đặc trưng nhiều bước đều học thuộc tổ hợp | `rbfmlp_nb`: head MLP 51.2 so với head đường đi 80.8 trên tổ hợp mới; lặp lại ở seed 0 (62.7 vs 81.8) | [ĐỐI CHỨNG] 2 seed |
| **Max thay vì sum** | Viterbi là kinh điển; mới là *dùng nó để chống relation mixing*, thay cho line graph của REL-RAG | Lập luận "relation mixing" (REL-RAG, Theorem 3.1) chỉ đúng với MPNN cộng dồn; max giữ mỗi walk là một tích riêng | Lập luận: [HÌNH THỨC] (viết thành Mệnh đề 2). Thực nghiệm sum vs max: **[THIẾU]** | [THIẾU] thực nghiệm |
| **Mệnh đề 1 (phân rã)** | Mới (phát biểu cho retrieval) | Điểm walk = Σ log π(rᵢ\|q); không phụ thuộc việc tổ hợp đã thấy hay chưa | Hiển nhiên từ định nghĩa; cần viết gọn kèm hệ quả | [HÌNH THỨC], chưa viết |
| **nb chính xác với 2 trạng thái/node** | **Mới** (NBFNet không xử lý; REL-RAG có được nhờ line graph, chi phí O(Σdeg²)) | Max-product chính xác trên walk không quay lui với top-2 Viterbi | Brute force 300 đồ thị (EXP-39). Tác dụng: trung tính WebQSP/CWQ, +2.9–4.3 GrailQA | [HÌNH THỨC] + [1 SEED] |
| **mm: walk trọn vẹn, dừng ở entity có tên** | **Mới**, riêng cho retrieval (link prediction chấm node, không có vấn đề tiền tố) | Sửa lỗi tiền tố / CVT ngập budget | 89.6 → 91.4 ID; 81.8 → 87.1 transfer (BENCHMARK §5) | [ĐỐI CHỨNG] [1 SEED] |
| **φ (nhân tử dừng)** | Mới (gần với "stop action" trong RL walk như MINERVA [KIỂM TRA]) | Sửa chain kết thúc bằng type và dừng sớm ở cầu nối | Chain hạng 1 đúng khi transfer 45.0 → 66.8; ansR transfer 90.3 → 91.4; zero-shot GTSQA 52.1 → 67.7 (EXP-45/46/47) | [ĐỐI CHỨNG], 4 seed ở transfer |
| **Chi phí** | — | MLP theo relation (vài trăm) thay vì theo triple (vài nghìn); không embedding entity | 4.5 so với 7.9 ms (WebQSP), 0.85M so với 4.22M tham số; chưa tính encoder BGE | [ĐỐI CHỨNG], **[THIẾU]** BGE + p95 |

### B. Tín hiệu train

| Thành phần | Nguồn gốc | Claim | Bằng chứng | Trạng thái |
|---|---|---|---|---|
| Nhận định "nhãn shortest path nhiễu" | **Kế thừa** SynthKGQA / GTSQA (Cattaneo et al., 2025): shortcut và parallel path; trên Wikidata, 4 hop chỉ 13% triple SP nằm trong subgraph gold; train bằng gold tăng EM 5–20% cho SR / RoG / SubgraphRAG | Không claim phát hiện | — | — |
| Đo lại trên Freebase (WebQSP, CWQ) | **Mới, nhỏ**: paper gốc chỉ đo trên Wikidata | Trên Freebase nhiễu nặng hơn ngay từ 1 hop (34–59% triple SP thuộc gold, Wikidata 91%), do CVT và cạnh song song; SP chứa 0/267 triple ràng buộc | EXP-48, EXP ràng buộc (docs/04 dòng ~416) | [HÌNH THỨC] (đếm trên dữ liệu) |
| Nhãn trail gold từ SPARQL (v2) | **Điều chỉnh**: SPARQL gold có sẵn trong WebQSP (Yih et al., 2016) / CWQ (Talmor & Berant, 2018). Cách dựng trail (đi chain trên subgraph, chỉ giữ trail kết thúc ở đáp án gold, thêm triple ràng buộc, SP dự phòng) là của mình | Nhãn sạch hơn, **không cần LLM** (REL-RAG cần GPT-4o) | ID tăng cho mọi bộ chấm triple: MLP +2.9, DDE +1.9, RBF +1.6 | [ĐỐI CHỨNG] |
| Nhãn và kiến trúc trực giao | **Mới** (phát hiện) | Nhãn sửa ID, kiến trúc sửa transfer | Transfer khi đổi SP → v2: DDE +2.8, RBF +0.2, MLP +5.2, REL-RAG **−4.1**; phần tăng của DDE nằm hết ở chain đã thấy (+8.5), tổ hợp mới **−3.7**. Transfer khi đổi kiến trúc ở cùng nhãn v2: +8.2 (so với MLP), +14.5 (so với DDE) | [ĐỐI CHỨNG] [1 SEED] |
| Prior BGE b(q, r) | **Kế thừa** BGE-M3 (Chen et al., 2024), LoRA trên WebQSP train | Có ích *chỉ khi* đi qua nhân tử theo relation | MLP: 0.0 / +1.1 (transfer / tổ hợp mới); RBF: +3.0 / +3.2 (bảng 2b) | [ĐỐI CHỨNG] [1 SEED] |
| Trọng số lớp dương (effective number) | **Kế thừa** Cui et al. (2019) | Không claim; chi tiết cài đặt của cấu hình chính | EXP-52: bỏ đi thì ansR gần như không đổi | Phụ lục |

### C. Đánh giá

| Thành phần | Nguồn gốc | Claim | Trạng thái |
|---|---|---|---|
| Chia nhóm "tổ hợp mới / chain đã thấy / relation chưa thấy" của CWQ theo nhãn train WebQSP | **Mới** (chẩn đoán) | Lỗi transfer là lỗi tổ hợp, không phải lỗi độ dài: SubgraphRAG 80.8 (đã thấy) so với 61.1 (mới) | [HÌNH THỨC] (định nghĩa) + [1 SEED]; **[CHỐT]** 587 hay 597 câu |
| QA chấm bằng LLM judge | **Kế thừa** giao thức của REL-RAG (email tác giả); judge v1h của mình | So được với số của REL-RAG | Đã có; **[THIẾU]** SubgraphRAG + T0 qua cùng judge |

---

## 0.3 Công trình gần nhất reviewer sẽ đưa ra, và câu trả lời

Phần Related work phải nêu đủ các bài này. Mỗi bài cần một câu "khác ở đâu" trỏ về bằng chứng.

| Công trình | Giống | Khác (và bằng chứng) |
|---|---|---|
| **NBFNet** (Zhu et al., 2021), A*Net (2023) | Bellman-Ford tổng quát, điều kiện theo truy vấn | Vector state, tham số theo lớp, PNA, head MLP → ablation hop và head MLP; mục tiêu link prediction chấm node, không có nb/mm |
| **Neural LP** (Yang et al., 2017), **DRUM** (2019) | Tích trọng số relation theo đường, khả vi | Attention relation *riêng từng bước*, gộp sum-product (nhân ma trận), điều kiện theo *relation truy vấn* chứ không phải câu hỏi tự nhiên, mục tiêu học luật. Ablation hop chính là lựa chọn thiết kế của chúng |
| **TransferNet** (Shi et al., EMNLP'21) | Điểm entity lan theo relation có điều kiện câu hỏi, nhiều bước | Truy vấn riêng từng bước [KIỂM TRA]; trả lời trực tiếp, không phải retrieval top-k cho LLM; không nb/mm |
| **SR** (Zhang et al., ACL'22) | Mở rộng path theo relation có điều kiện câu hỏi; train bằng SP | Phụ thuộc lịch sử + beam search (xấp xỉ), RBF chính xác trên mọi walk; SR là một baseline trong paper GTSQA và yếu với relation chưa thấy |
| **RoG** (Luo et al., ICLR'24), GCR | Relation path làm đơn vị suy luận | LLM sinh plan, tốn kém; RBF là retriever 0.85M tham số |
| **REL-RAG** (ICML'26) | Cùng chẩn đoán "relation mixing", cùng mục tiêu transfer | Đổi đồ thị (line graph) so với đổi phép gộp; nhãn GPT-4o so với SPARQL; 130× chậm hơn; transfer kém hơn (61.9 vs 87–90) |
| **ULTRA** (Galkin et al., ICLR'24) | Tổng quát hoá sang relation chưa thấy | Học trên đồ thị relation, KG completion; RBF đạt relation chưa thấy nhờ embedding văn bản của relation [nêu như hướng khác, không so số] |

**Câu chốt cho Related work:** *các thành phần riêng lẻ đều đã có; bài cho thấy chính các lựa chọn khác biệt của từng mô hình trước (tham số theo bước, lịch sử, head trên biểu diễn, gộp cộng dồn) là thứ phá tổng quát hoá tổ hợp trong retrieval.* Lập luận này chỉ đứng vững khi đủ 4 ablation: hop ✓, head MLP ✓, sum vs max ✗, lịch sử ✗.

---

## 0.4 Cái gì còn kém, và vì sao

Viết thẳng trong bài (§4.7 và Limitations). Mỗi điểm phải có *cơ chế*, không chỉ có số.

1. **ID kém retriever MLP nhìn entity 1–2 điểm** (93.0 so với 94.8, nhãn v2).
   - Cơ chế: π không nhìn entity, nên các chain song song cùng mẫu relation hoà điểm. 76% điểm trong top-100 hoà nhau (EXP-46 E1). Câu 1 bước cần bằng chứng entity / type.
   - Bằng chứng cơ chế: trước mm, câu 1 bước 85.7 so với 94.5 của DDE (docs/11 §7). Đây là cái giá có chủ đích, đổi lấy +8–11 transfer.
2. **CWQ → WebQSP với nhãn SP thua checkpoint REL-RAG** (87.2 so với 90.9).
   - Giả thuyết: setting này giống ID (WebQSP gần như toàn 1–2 hop), nên chất lượng nhãn quyết định; REL-RAG train bằng nhãn GPT-4o sạch hơn SP. Với nhãn v2, RBF vượt (91.6).
   - Trạng thái: giả thuyết khớp với phát hiện "nhãn sửa ID" ở trên, nhưng chưa kiểm trực tiếp.
3. **Câu giao nhiều anchor** (GTSQA 3+ seed: 53.9 ansR@200).
   - Cơ chế: hợp / giao mềm bằng logaddexp, không có toán tử giao đúng nghĩa; mọi retriever trong paper GTSQA cũng yếu ở đây.
4. **Một walk tốt nhất mỗi node**: không cộng dồn được nhiều bằng chứng yếu. Đây là mặt trái của max.
5. **BGE làm PathHit transfer giảm** (65.9 → 62.5) dù ansR tăng.
   - Giả thuyết: BGE đẩy relation ràng buộc / đáp án lên (Cons-R 39.7 → 49.8), chiếm chỗ triple của chain trong top-50. Khớp với số, chưa kiểm trực tiếp.
6. **Retrieval tốt hơn không chuyển thành QA tốt hơn nhiều**: QA ngang REL-RAG (F1 thấp hơn 0.3–1).
   - Cơ chế: trần dữ liệu (19.3% câu CWQ không có đáp án trong subgraph; khoảng 8% cần literal) và reasoner 8B là nút thắt. Đổi checkpoint retrieval tốt hơn 1 điểm ansR không đổi QA (docs/15 §4.3).
7. **Một seed** ở phần lớn bảng; phương sai transfer 2.7 điểm với bản SP.

## 0.5 Cái gì tốt hơn, và chuỗi chứng minh

Mỗi claim tốt hơn đi theo đúng 4 bước. Thiếu bước nào thì reviewer sẽ hỏi bước đó.

| Bước | Transfer / tổ hợp | Tốc độ | Nhãn |
|---|---|---|---|
| 1. Chẩn đoán | SubgraphRAG: đã thấy 80.8, mới 61.1 | Line graph O(Σdeg²); MLP theo triple | SP nhiễu: 26–59% triple SP thuộc gold (EXP-48) |
| 2. Cơ chế đề xuất | π dùng chung, không lịch sử, không head, max chính xác | MLP theo relation + scatter_max không tham số | Trail gold từ SPARQL |
| 3. Kết quả | Tổ hợp mới 84.5–87.7; transfer +17 so với SubgraphRAG | 1.75–2× nhanh hơn SubgraphRAG, 130× nhanh hơn REL-RAG | ID +1.6–2.9 cho mọi bộ chấm triple |
| 4. Bỏ cơ chế thì mất | hop → 82.7; head MLP → 51.2; sum → [THIẾU] | (không cần) | Đổi nhãn không sửa được tổ hợp mới (DDE 61.1 → 57.4) |

## 0.6 Danh sách đóng góp cho Intro (bản ACL, 3 gạch)

1. **Chẩn đoán.** Chúng tôi chỉ ra rằng lỗi transfer của retriever KGQA chủ yếu là lỗi tổng quát hoá tổ hợp, đo bằng cách chia câu theo việc chuỗi relation đã xuất hiện trong nhãn train hay chưa. Chúng tôi cũng xác nhận trên Freebase rằng nhãn shortest-path nhiễu nặng hơn trên Wikidata, và tách rõ hai vấn đề: nhiễu nhãn (ảnh hưởng in-distribution) và tổ hợp (ảnh hưởng transfer).
2. **Mô hình.** RBF-Ret: một retriever chấm triple bằng walk trọn vẹn tốt nhất, với nhân tử không phụ thuộc bước và lịch sử, suy luận max-product chính xác, walk không quay lui chính xác với 2 trạng thái mỗi node, và max-marginal của walk trọn vẹn. RBF giữ giao diện của SubgraphRAG, có ít hơn 5× tham số và chấm nhanh hơn 1.75–2×.
3. **Bằng chứng.** Ablation có đối chứng cho thấy mỗi lựa chọn kiểu mô hình trước (tham số theo bước, head trên biểu diễn) phá tổng quát hoá tổ hợp. Ở cùng nhãn, RBF tốt nhất về transfer dưới cả nhãn SP lẫn nhãn trail gold (+8 đến +29 ansR@50 so với baseline mạnh nhất), và zero-shot tốt hơn SubgraphRAG +27–32 trên ba tập ngoài.

## 0.7 Thí nghiệm còn thiếu, xếp theo mức đe doạ claim

| # | Việc | Đe doạ claim nào nếu thiếu | Chi phí |
|---|---|---|---|
| 1 | SubgraphRAG DDE + nhãn v2 | "RBF tốt nhất trên nhãn mới" | **xong 11-15**: 92.3 / 72.8; RBF +14.5 transfer, +27.1 tổ hợp mới (Bảng 2b, 2c) |
| 2 | Sum thay max trong cùng khung | Phân biệt với Neural LP / NBFNet / REL-RAG Theorem | 1 cờ trong `rbf.py` + 1 run |
| 3 | π có lịch sử (điều kiện theo relation trước) | Phân biệt với SR | thêm đầu vào z_{r_prev}; 1 run |
| 4 | 3 seed cho bảng 1, 2b, 6 + bootstrap CI | Mọi claim | ~6–9 run local |
| 5 | Latency gồm encoder BGE, p95, ghi GPU | "Nhanh hơn SubgraphRAG" | nhỏ |
| 6 | SubgraphRAG + T0 qua judge | Bảng QA | server vLLM + judge (~$0.2) |
