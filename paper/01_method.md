# 3. Phương pháp: RBF-Ret (Relevance-gated Bellman-Ford Retriever)

*Bản nháp v0 (11-13). Viết đầu tiên theo flow Method → Thực nghiệm → Intro → Abstract → Conclusion. Mọi con số và claim có nguồn ở `docs/`, `BENCHMARK.md`, `retrieve/exp_qrdde/rbf.py`. Chỗ đánh dấu **[TODO]** là thí nghiệm chưa chạy; **[CHỐT]** là quyết định viết bài chưa chốt.*

---

## 3.0 Ý tưởng một đoạn

SubgraphRAG chấm **từng triple độc lập** bằng một MLP trên [z_q; z_h; z_r; z_t; DDE]. Cách này nhanh và đơn giản, nhưng mô hình học thuộc *tổ hợp* relation xuất hiện trong train, nên khi gặp chuỗi relation mới (WebQSP → CWQ) thì recall sụt mạnh. REL-RAG sửa bằng cách chuyển sang **line graph** (mỗi triple là một node) để mô hình hoá chuyển tiếp relation → relation. Đổi lại, số cạnh tăng 83–107×, cần nhãn rational path từ GPT-4o, và retriever chậm hơn khoảng 7×.

RBF giữ nguyên entity graph và giao diện top-k triple của SubgraphRAG, nhưng **thay bộ chấm triple bằng một bộ chấm đường đi phân rã theo bước**:

- Tham số học được chỉ là một **nhân tử một bước** π(r | q): xác suất câu hỏi q đi qua relation r, theo một trong hai chiều.
- Điểm của một walk k bước là **tích** k nhân tử. Điểm của triple là walk *trọn vẹn* tốt nhất đi qua triple đó.
- Phép tính chính xác bằng Bellman-Ford trên nửa vành (max, ×) với T = 3 bước. Chi phí tuyến tính theo số cạnh.

Hệ quả: một chuỗi relation chưa từng thấy nhưng gồm các relation đã thấy vẫn được chấm đúng *bằng cấu trúc*, không cần học lại.

---

## 3.1 Bài toán và giao diện

- Đầu vào: câu hỏi q, subgraph G_q = (V, E) (Freebase, của SubgraphRAG), tập topic entity (anchor) A_q ⊆ V.
- Đầu ra: điểm s(e) cho mọi triple e = (h, r, t) ∈ E. Top-k triple theo s được đưa cho LLM.
- **Giao diện giữ nguyên như SubgraphRAG:** cùng subgraph, cùng embedding văn bản GTE cho câu hỏi và relation, cùng đầu ra top-k triple. Mọi prompt và reasoner của SubgraphRAG dùng lại được mà không đổi.

## 3.2 Nhân tử một bước π(r | q)

$$
\pi(r \mid q) = \sigma\big(\mathrm{MLP}\big([\,z_q;\ z_r;\ z_q \odot z_r;\ \mathrm{lex}(q, r);\ \cos(z_q, z_r);\ b(q, r)\,]\big)\big) \in (0,1)^2
$$

- z_q, z_r: embedding GTE (1024 chiều) của câu hỏi và của tên relation.
- lex(q, r): độ trùng từ giữa câu hỏi và tên relation.
- b(q, r): prior tuỳ chọn, gồm 2 cột, là cosine giữa câu hỏi và relation từ một encoder BGE-M3 đã tinh chỉnh (§3.7).
- Hai đầu ra: π→ cho bước xuôi h → t, π← cho bước ngược t → h.
- MLP 3 lớp, hidden 256. Toàn bộ mô hình có **0.85M tham số**, so với 4.2M của MLP SubgraphRAG (đo trong `rapl_faithful/runs/benchmark_*.json`).

**Điểm khác cốt lõi:** π **không nhìn entity và không nhìn vị trí bước**. Nhân tử chỉ phụ thuộc vào (q, r, chiều). Một relation được tính cùng một điểm, dù nó là bước 1 hay bước 3, dù đi sau relation nào. Đây là lựa chọn có chủ đích (§3.9, ablation "hop").

## 3.3 Lan truyền max-product (Bellman-Ford trên nửa vành Viterbi)

Với mỗi anchor a ∈ A_q, khởi tạo log p_a⁰(v) = 0 nếu v = a, còn lại là −∞. Lặp T = 3 bước:

$$
\log p_a^{t+1}(v) = \max\Big(\log p_a^{t}(v),\ \max_{(u, r, v) \in E} \big[\log p_a^{t}(u) + \log \pi_{\rightarrow}(r \mid q)\big],\ \max_{(v, r, u) \in E} \big[\log p_a^{t}(u) + \log \pi_{\leftarrow}(r \mid q)\big]\Big)
$$

- log p_a(v) là log-điểm của **walk tốt nhất** từ a tới v.
- Điểm của walk w = (r₁, …, r_k) là **tổng log nhân tử**: s(w) = Σᵢ log π(rᵢ | q).

**Mệnh đề 1 (phân rã, nháp).** Điểm của mọi walk chỉ phụ thuộc vào tập (relation, chiều) trên walk và câu hỏi q. Nếu π xếp đúng các relation r₁, …, r_k cho câu q, thì walk (r₁, …, r_k) được chấm đúng, kể cả khi tổ hợp (r₁, …, r_k) chưa từng xuất hiện trong nhãn train. Không có tham số nào gắn với cặp (rᵢ, rᵢ₊₁).
**[TODO]** Viết thành mệnh đề hình thức, kèm điều kiện thế nào là "xếp đúng".

*Vì sao dùng max, không dùng sum:* sum-product cộng dồn mọi walk tới v. Một hub như timezone hay type có hàng trăm walk yếu, tổng của chúng lấn át một walk mạnh. Max-product giữ đúng **một** bằng chứng tốt nhất, nên điểm của triple luôn giải thích được bằng một đường cụ thể. Đường đó cũng là đường được trình bày cho LLM trong prompt dạng path (P2).
**[TODO]** Ablation sum so với max trong cùng khung (§3.9).

## 3.4 Walk không quay lui (nb), chính xác với hai trạng thái mỗi node

**Vấn đề.** Walk dạng "nảy" (u →r→ v →r⁻¹→ u′), tức đi xuôi relation r rồi quay ngược ngay trên r, có điểm π(r)², rất cao nếu r liên quan. Từ một hub, các bước nảy (anh em → cha → anh em) làm ngập budget.

**Giải pháp.** Cấm bước đi ngược đúng relation vừa đi. Max-product chính xác trên walk không quay lui chỉ cần lưu mỗi node **hai giá trị**: điểm tốt nhất kèm nhãn bước cuối, và điểm tốt nhất có nhãn bước cuối khác (Viterbi top-2, `_top2_merge` trong `rbf.py`). Đã kiểm tra bằng brute force trên 300 đồ thị.

- Đây chính là tính chất mà line graph của REL-RAG có được nhờ coi mỗi cạnh là một trạng thái. Chi phí của nó là O(Σ deg²) cạnh chuyển trạng thái, trong khi RBF chỉ cần 2 trạng thái mỗi node.
- Tác dụng: trung tính trên WebQSP và CWQ, +2.9 / +3.9 / +4.3 ansR trên GrailQA (EXP-39).

## 3.5 Max-marginal của walk trọn vẹn (mm) và nhân tử dừng φ

**Vấn đề.** Điểm của một tiền tố walk không bao giờ thấp hơn điểm của walk đầy đủ, vì mỗi bước nhân thêm một số ≤ 1. Hậu quả:
- hop "anchor → CVT" luôn xếp trên hop "CVT → đáp án", nên các node CVT (ví dụ "member" lặp khoảng 80 lần) làm ngập budget;
- walk dừng sớm ở entity cầu nối hoà điểm với walk đầy đủ.

**mm.** Điểm của triple e là walk **trọn vẹn** tốt nhất đi qua e: điểm của tiền tố từ anchor tới e, cộng điểm phần tiếp nối tốt nhất sau e (tối đa 2 bước, `COMPLETION_STEPS`), với điều kiện walk chỉ được **dừng ở entity có tên** (không dừng ở CVT):

$$
s_a(e) = \underbrace{\mathrm{path}_a(e)}_{\text{tiền tố qua } e} + \underbrace{\mathrm{after}(e)}_{\text{tiếp nối tốt nhất, dừng ở entity có tên}}
$$

- Không thêm tham số. Chỉ bật lúc test, vì bật khi train không tốt hơn (BENCHMARK §5).
- Tác dụng: WebQSP ansR@50 89.6 → 91.4; WebQSP → CWQ 81.8 → 87.1.

**Nhân tử dừng φ(stop | q, r, chiều).** Đây là head thứ hai, có cùng đầu vào với π. Nó cho xác suất rằng walk *kết thúc* sau bước qua r, tức r là relation đáp án của câu hỏi. Walk trọn vẹn trả log φ của bước cuối thay vì dừng miễn phí.
- Sửa hai lỗi xếp hạng chain khi transfer (EXP-45): chain kết thúc bằng `notable_types` (21.1% chain hạng 1) và walk dừng sớm ở cầu nối (12.7%).
- Chain hạng 1 đúng khi transfer: 45.0 → 66.8; ansR@50 transfer: 90.3 → 91.4.
- φ vẫn chỉ phụ thuộc (q, r), nên không phá Mệnh đề 1.
- **[CHỐT]** Có đưa φ vào phương pháp chính không? Run QA hiện tại dùng checkpoint *không* có φ (`rbfnb_bge_wl_sparql2_s42`). Bản có φ (`abl_bce_stop_scratch_*`) tốt hơn ở retrieval và external, nhưng chưa có QA.

## 3.6 Nhiều anchor

- Hợp: union(e) = max_a s_a(e).
- Giao: inter(e) là cùng walk đó, khi đầu xa của nó cũng tới được từ các anchor khác (t-norm tích).
- Điểm cuối: s(e) = logaddexp(union(e), inter(e)). Khi chỉ có một anchor, s(e) = union(e) + log 2.

## 3.7 Huấn luyện

- **Loss:** s(e) là log của một xác suất ≤ 1, được đổi sang logit (`log_to_logit`) rồi tính BCE với nhãn triple. Nếu dùng φ thì thêm BCE của φ trên bước cuối của các trail gold đi vào đáp án. Hai head π và φ train chung từ đầu (EXP-46: tốt hơn post-tuning, ổn định qua 4 seed).
- **Nhãn:** trail gold từ SPARQL (v2), xem §3.7.1.

### 3.7.1 Nhãn: từ shortest path sang trail gold

**Vấn đề (kế thừa).** Các retriever KGQA trên WebQSP / CWQ (SubgraphRAG, SR, GNN-RAG) train bằng nhãn *shortest path* (SP): mọi triple trên một đường ngắn nhất giữa topic và đáp án. Cattaneo et al. (2025, SynthKGQA / GTSQA) chỉ ra trên Wikidata rằng nhãn này sai theo hai cách:
- **Đường tắt:** có đường ngắn hơn chain đúng nhưng mang suy luận sai (ví dụ một cạnh "canonization status" thay cho chuỗi 3 bước "cháu của");
- **Đường song song:** nhiều đường cùng độ dài, chỉ một đường đúng.

Họ đo được: với câu 4 bước, chỉ 13% triple SP nằm trong subgraph gold. Train bằng subgraph gold làm EM tăng 5–20% cho SR, RoG và SubgraphRAG. **[KIỂM TRA]** số bảng / hình (bản arXiv v2: Table 3, Table B2; docs/04 ghi Table 4 / Table 6 theo bản TMLR).

**Đo lại trên Freebase (mới, nhỏ).** GTSQA có subgraph gold; WebQSP và CWQ thì không, nhưng có SPARQL gold. Chúng tôi dựng trail gold từ chain của truy vấn (§ dưới) và lặp lại phép đo của Cattaneo et al. (EXP-48):

| Tập | hop | %GT nằm trong SP | %SP nằm trong GT |
|---|---|---|---|
| Wikidata (Cattaneo et al.) | 1 / 2 / 3 / 4 | 100 / 89.8 / 54.7 / 27.5 | 91.0 / 52.7 / 29.6 / 13.3 |
| WebQSP train | 1 / 2 | 100 / 86.2 | 57.7 / 26.4 |
| CWQ train | 1 / 2 / 3 / 4+ | 100 / 92.2 / 39.4 / 55.3 | 38.7 / 28.2 / 20.1 / 19.2 |

- **Freebase nhiễu nặng hơn Wikidata ngay từ 1 hop:** chỉ 39–58% triple SP thuộc gold, so với 91%. Nguyên nhân: node CVT và cạnh song song (một cặp entity nối bởi nhiều relation).
- **Câu dài thiếu đúng phần cần học:** từ 3 hop, SP bỏ sót 45–61% triple gold. Ở CWQ 3 hop, SP *ngắn hơn* 2 hop (12.3 so với 23.4 triple), tức SP đi đường tắt.
- **SP không chứa ràng buộc:** 0 / 267 triple ràng buộc của WebQSP nằm trong nhãn SP. Ràng buộc ("năm 2010", "giới tính nữ") không bao giờ nằm trên đường ngắn nhất tới đáp án.

**Cách dựng nhãn v2 (điều chỉnh, của mình).**
1. Lấy chain (predicate, chiều) và triple ràng buộc từ SPARQL gold (WebQSP: InferentialChain + Constraints; CWQ: phân tích truy vấn).
2. Đi chain trên subgraph của câu, từ topic entity, và **chỉ giữ trail kết thúc ở một đáp án gold**. Cắt ngược để bỏ nhánh không dẫn tới đáp án.
3. Thêm triple ràng buộc gắn vào node trên trail.
4. Câu mà chain không đi được tới đáp án trong subgraph thì giữ nhãn SP (dự phòng). WebQSP: 2,605 / 2,848 câu train + val dùng v2. **[TODO]** số tương ứng cho CWQ.

Nhãn chỉ dùng dữ liệu có sẵn của benchmark, **không gọi LLM**. REL-RAG cần GPT-4o (cộng DeepSeek) để lọc rational path.

**Vì sao không coi đây là đóng góp chính.** Nhận định "nhãn gold tốt hơn SP" đã có (Cattaneo et al.). Dùng SPARQL của WebQSP / CWQ là hiển nhiên khi đã có nhận định đó. Đóng góp của bài ở phần nhãn là *phát hiện trực giao* (§4.3, bảng 2c): nhãn sạch sửa in-distribution cho mọi bộ chấm, nhưng không sửa transfer; chỉ kiến trúc sửa được transfer.
- **Prior BGE b(q, r):** BGE-M3 LoRA tinh chỉnh trên cặp (câu hỏi, relation) từ nhãn SPARQL v2, chỉ dùng WebQSP train, tức cùng dữ liệu retriever được train (EXP-41). b(q, r) là một đặc trưng thêm vào đầu vào của π, không thay π.
  - **Vì sao cần.** π là nhân tử *theo relation*, nên chất lượng của nó bị chặn bởi việc so câu hỏi với relation tốt đến đâu. Cosine GTE xếp hạng relation gold kém, nhất là khi transfer (test, gold = relation của chain và ràng buộc trong truy vấn gold):

    | Điểm (q, r) | WebQSP R@5 / R@10 / MRR | CWQ R@5 / R@10 / MRR |
    |---|---|---|
    | cosine GTE | 55.2 / 67.2 / 41.8 | 31.4 / 42.9 / 38.9 |
    | lexical | 37.9 / 44.1 / 32.8 | 37.7 / 47.9 / 43.8 |
    | BGE-M3 tinh chỉnh | **77.9 / 86.1 / 73.5** | **52.1 / 66.1 / 61.7** |

  - **Vì sao công bằng.** (i) Không dùng thêm dữ liệu ngoài train. (ii) Lõi RBF *không* BGE đã vượt SubgraphRAG khi transfer (§4.3). (iii) Cùng prior BGE đó, đưa vào retriever MLP theo triple thì không tăng (79.1 → 79.1 ansR@50 transfer), đưa vào RBF thì tăng +3.0. Tức là lợi ích của BGE đi qua *cấu trúc nhân tử theo relation*, không phải tự nó (bảng 2b, §4.3).
  - Cái giá: thêm encoder BGE-M3 (568M) lúc inference, chỉ chạy trên cặp (câu hỏi, relation), khoảng vài trăm cặp mỗi câu. **[TODO]** đo vào latency.
- **Ranh giới phương pháp / tín hiệu train.** Phương pháp = lõi RBF (π + nb + mm, ± φ). Nhãn SPARQL v2 và prior BGE là tín hiệu train, trình bày thành ablation cộng dần (§4.6).
- *[GHI CHÚ NỘI BỘ, không đưa vào bài chính] Checkpoint chính (`rbfnb_bge_wl_sparql2_s42`) có thêm trọng số lớp dương kiểu effective-number (Cui et al., 2019). EXP-52: bỏ nó thì ansR@50 gần như không đổi (93.0 → 94.0 ID, 90.3 → 90.5 transfer). Chỉ cần một dòng ở phụ lục cài đặt để tái lập được.*

## 3.8 Độ phức tạp

| | Chi phí mỗi câu | Bộ nhớ thêm |
|---|---|---|
| SubgraphRAG | DDE (đếm khoảng cách, không học) + 1 MLP trên mỗi triple, đầu vào khoảng 4×1024 chiều | không |
| REL-RAG | dựng line graph: O(Σ_v deg(v)²) cạnh, median 147k cạnh mỗi câu WebQSP; GCN 2 lớp; decode best-first | line graph median 59 MB/câu nếu lưu sẵn |
| **RBF** | MLP trên **mỗi relation** (\|R\| ≪ \|E\|), rồi T·A lượt `scatter_max` trên \|E\| cạnh, cộng 2 bước mm | không |

Điểm nhanh của RBF: MLP chạy trên khoảng vài trăm relation thay vì vài nghìn triple, và không cần embedding entity. Phần còn lại là phép max/scatter không có tham số. Số đo thực tế ở 02, §4.4.

## 3.9 RBF khác gì SubgraphRAG và NBFNet

Đây là phần trả lời trước câu hỏi của reviewer: *"Đây chỉ là NBFNet áp vào retrieval?"*

### Bảng so sánh kiến trúc

| Trục | SubgraphRAG | NBFNet (Zhu et al., 2021) | REL-RAG | **RBF (ours)** |
|---|---|---|---|---|
| Đồ thị | entity graph | entity graph | **line graph** (triple = node) | entity graph |
| Đơn vị chấm | triple, độc lập | node (cặp nguồn, đích) | triple / path (decode) | triple, qua walk trọn vẹn |
| Thông tin cấu trúc | DDE: đếm khoảng cách theo hướng, không học | biểu diễn đường đi học được | GCN trên line graph | walk có trọng số học được |
| Trạng thái của node | không có | **vector** h_v ∈ ℝ^d | vector của mỗi triple | **vô hướng**: log-xác suất walk tốt nhất |
| Thông điệp | không có | h_u ⊗ w_q(r), vector, theo kiểu DistMult/RotatE | GCN | log p(u) + log π(r \| q), vô hướng |
| Gộp | không có | PNA / sum / mean (nơ-ron) | sum (GCN) | **max chính xác** (nửa vành Viterbi) |
| Tham số theo bước | không | **riêng từng lớp** (W_t) | riêng từng lớp | **dùng chung cho mọi bước** |
| Đầu ra cuối | MLP trên mỗi triple | MLP trên h_v | decode path | không có head: điểm là log-xác suất walk |
| Quay lui | không áp dụng | không xử lý | tránh nhờ trạng thái cạnh | **nb chính xác, 2 trạng thái/node** |
| Dừng ở CVT / walk dở dang | không áp dụng | không áp dụng | decode heuristic | **mm + φ** |
| Nhãn | SP | link (KG completion) | rational path từ GPT-4o | SP hoặc SPARQL gold, không cần LLM |
| Mục tiêu | top-k cho LLM | link prediction | path cho LLM | top-k cho LLM |

### Năm điểm khiến RBF không phải "NBFNet cho retrieval"

1. **Nửa vành vô hướng, chính xác.** NBFNet dùng khung Bellman-Ford tổng quát nhưng tham số hoá bằng vector và bộ gộp nơ-ron, nên điểm của nó *không còn* phân rã được thành tích theo từng đường. RBF giữ đúng nửa vành (max, ×) trên số vô hướng, nên Mệnh đề 1 đúng chính xác: điểm của walk bằng tích các nhân tử.
2. **Một nhân tử dùng chung cho mọi bước.** NBFNet có W_t riêng ở từng lớp.
   - Bằng chứng (EXP-46, ablation "hop": cho π biết bước đầu hay bước sau): nhóm chain đã thấy tăng 93.6 → 96.2, nhưng nhóm **tổ hợp mới giảm 87.7 → 82.7**, nhóm relation chưa thấy giảm 87.4 → 78.9, và ansR@50 transfer giảm 90.3 → 87.8.
   - Chỉ một bit vị trí là đủ để mô hình học thuộc vị trí của relation.
3. **Không có head trên biểu diễn.** NBFNet đưa h_v qua một MLP. Mọi head nhìn được đặc trưng nhiều bước đều học thuộc tổ hợp.
   - Bằng chứng (BENCHMARK §5, `rbfmlp_nb`): thêm một MLP nhìn đặc trưng đường đi cùng relation, thì trên nhóm tổ hợp mới head MLP chỉ đạt **51.2**, so với 80.8 của head đường đi. Mức 51.2 ngang các retriever MLP theo triple (SubgraphRAG DDE 61.1; MLP có kênh điểm relation 65.0).
4. **Đầu ra ở mức triple, là walk *trọn vẹn*.** Link prediction chấm node đích. Retrieval cho LLM cần chấm *cạnh* sao cho mọi cạnh trên chain được giữ. mm và φ giải bài toán riêng của retrieval, không tồn tại trong NBFNet: tiền tố và CVT ngập budget, chain kết thúc bằng type.
5. **nb chính xác.** NBFNet không xử lý walk quay lui. RBF xử lý chính xác với chi phí 2 trạng thái mỗi node.

**[TODO, ưu tiên cao]** Chạy baseline "NBFNet-style" trong cùng khung, cùng dữ liệu và nhãn, gồm:
- (a) gộp bằng sum thay vì max;
- (b) tham số riêng theo bước (đã có một phần: "hop");
- (c) trạng thái vector với head MLP.
Báo ansR@50 ở ID, transfer, nhóm tổ hợp mới, và latency. Đây là bảng quyết định câu chuyện novelty (docs/13 §5 mục 3).

### So với SubgraphRAG: giữ gì, đổi gì

- **Giữ:** subgraph, embedding GTE, giao diện top-k triple, tính đơn giản (một MLP nhỏ, một lượt forward không lặp theo độ dài input), chi phí tuyến tính.
- **Đổi:**
  - MLP theo triple + DDE được thay bằng nhân tử theo relation + lan truyền.
  - Thông tin cấu trúc chuyển từ đặc trưng *đếm* (DDE) sang *xác suất walk có điều kiện theo câu hỏi*.
  - Không còn embedding entity, nên mô hình không học thuộc entity hay tổ hợp.

### Lợi ích đến từ kiến trúc, không từ tín hiệu train

Đây là phần trả lời trước câu hỏi thứ hai của reviewer: *"RBF tốt hơn nhờ BGE và nhãn SPARQL?"* Bảng 2b (§4.3) giữ cố định nhãn (SPARQL v2) và seed, rồi đổi chéo kiến trúc × prior BGE:

| ansR@50 transfer / tổ hợp mới | không BGE (GTE) | + BGE | Δ BGE |
|---|---|---|---|
| MLP theo triple (DDE + kênh điểm relation) | 79.1 / 65.0 | 79.1 / 66.1 | 0.0 / +1.1 |
| **RBF** | **87.3 / 84.5** | **90.3 / 87.7** | **+3.0 / +3.2** |
| Δ kiến trúc | +8.2 / +19.5 | +11.2 / +21.6 | |

Ba điểm rút ra:
1. **Kiến trúc tạo ra transfer.** Cùng nhãn, cùng đặc trưng GTE, đổi MLP sang RBF: +8.2 ansR@50 transfer và **+19.5** trên nhóm tổ hợp mới. Mức tăng này lớn hơn nhiều so với BGE (+3).
2. **Nhãn không tạo ra transfer.** Nhãn SPARQL nâng ID cho cả hai kiến trúc, nhưng transfer gần như đứng yên: SubgraphRAG 70.0 → 70.7, RBF 87.1 → 87.3.
3. **Kiến trúc mới làm tín hiệu relation có ích.** Một relation score tốt hơn chỉ là một feature phụ trong MLP theo triple (MLP + entity + DDE vẫn quyết định thứ hạng). Trong RBF, nó đi thẳng vào nhân tử π(r | q), nên nhân qua mọi bước của walk.

Phân rã mức tăng transfer so với SubgraphRAG (70.0 → 90.3, +20.3): kiến trúc +17.1 (cùng nhãn SP), nhãn v2 +0.2, BGE +3.0. Tức khoảng **85% đến từ kiến trúc**. *(Một seed; nhiễu giữa các lần train khoảng 0.2–0.6.)*

### So với REL-RAG

- Cùng mục tiêu: tránh "relation mixing".
- REL-RAG cho rằng phải đổi đồ thị. RBF cho thấy chỉ cần đổi **phép gộp**: lập luận relation mixing chỉ đúng với MPNN *cộng dồn*, còn max-product giữ mỗi walk là một tích riêng.
- Cái giá tránh được: line graph, nhãn GPT-4o, decode tự do với số triple thay đổi.
