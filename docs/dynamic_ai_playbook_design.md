# KIẾN TRÚC HỆ THỐNG: DYNAMIC AI PLAYBOOK
## Mô hình Quản lý Ngữ cảnh Đa tầng cho Agentic AI

### 1. Ý tưởng cốt lõi: Quyển sách "Sống" (The Queryable Book)
Thay vì nạp toàn bộ kịch bản/quy luật vào prompt khiến mô hình bị quá tải và suy giảm hiệu suất (hiện tượng Lost in the Middle), hệ thống sẽ được thiết kế như một Quyển sách bách khoa toàn thư.

**Quyển sách này không được đọc từ đầu đến cuối, mà được đọc qua Mục lục.**
- **Lời nói đầu (Preface):** Các quy tắc tối quan trọng, bất di bất dịch (Luôn nằm trong bộ nhớ cache).
- **Mục lục (Table of Contents - ToC):** Đóng vai trò là bộ định tuyến (Semantic Router).
- **Các Chương (Chapters/Sections):** Các cụm quy luật (Chunks) được phân loại theo từng nghiệp vụ, lưu trữ trong Vector Database.

---

### 2. Cấu trúc Lưu trữ Quyển sách (Storage Architecture)
Hệ thống chia bộ nhớ thành 3 tầng (Multi-tier Memory):

#### 2.1. Tầng 1: Lời nói đầu (Core Rules & System Instructions)
- **Nội dung:** Định dạng đầu ra cơ bản, persona của AI, và các quy tắc cấm (ví dụ: không ảo giác, luôn dùng JSON).
- **Kỹ thuật:** Sử dụng Context Caching. Dữ liệu này được nạp lên LLM API một lần và lưu lại KV Cache. Mọi request sau này đều dùng lại cache này để tiết kiệm chi phí và giảm độ trễ gần như bằng 0 cho phần system prompt.

#### 2.2. Tầng 2: Mục lục Động (The Routing Index)
- **Nội dung:** Một danh sách tóm tắt (Metadata) về các nhóm nghiệp vụ mà AI đã học được.
  - *Ví dụ:* Chương 1: Xử lý khiếu nại khách hàng; Chương 2: Quy trình viết code Python; Chương 3: Phân tích báo cáo tài chính.
- **Kỹ thuật:** Lưu trữ dưới dạng Text thông thường hoặc một Vector Index nhỏ. Kích thước cực nhẹ, luôn được nạp vào Working Memory để AI biết "mình cần tìm thông tin ở trang nào".

#### 2.3. Tầng 3: Nội dung chi tiết (The Chapters - Persistent Memory)
- **Nội dung:** Kịch bản chi tiết, các case-study, quy luật logic phức tạp.
- **Kỹ thuật:** Dùng Vector Database (RAG). Mỗi chương là một Namespace/Collection. Dữ liệu được cắt nhỏ (Chunking) theo từng đoạn quy luật hoàn chỉnh.

---

### 3. Luồng Thực thi Nhiệm vụ (Execution Flow)
Khi có một nhiệm vụ mới (Task), hệ thống sẽ hoạt động theo quy trình 4 bước bắt chước cách con người tra cứu sách:

#### Bước 1: Tra cứu Mục lục (Routing)
- **Input:** Yêu cầu công việc của user.
- **Agent** nhận yêu cầu và quét qua Mục lục (ToC) để quyết định xem nghiệp vụ này thuộc "Chương" nào.
- **Hành động:** Agent tự động sinh ra một truy vấn tìm kiếm (Search Query) nhắm đích xác vào Chương đó.

#### Bước 2: Đọc trang sách liên quan (Targeted Retrieval)
Dùng Search Query từ Bước 1 để truy xuất (Retrieve) Top-K quy luật/kịch bản liên quan nhất từ phần nội dung chi tiết (Vector DB).
- **Lợi ích:** Đảm bảo ngữ cảnh lấy ra cực kỳ sạch (High Signal-to-Noise Ratio), không bị lẫn lộn quy tắc của nghiệp vụ khác.

#### Bước 3: Lắp ráp Ngữ cảnh (Context Assembly)
Gộp các thành phần lại thành một Prompt hoàn chỉnh đưa cho LLM. Để khắc phục triệt để lỗi quên thông tin ở giữa (Lost in the middle), Prompt được cấu trúc theo nguyên tắc Tối ưu hóa vị trí (Positional Optimization):

**[CONTEXT CACHE]** (Đã load sẵn)
- Lời nói đầu: Core Rules (Persona, rules bất di bất dịch)

**[ĐẦU PROMPT]**
- Mục tiêu chính của công việc hiện tại.
- Các quy luật/kịch bản QUAN TRỌNG NHẤT vừa retrieve được (Xếp hạng 1, 2).

**[GIỮA PROMPT]**
- Thông tin nền, bối cảnh phụ của user.
- Các quy luật bổ sung (Xếp hạng 3, 4, 5).

**[CUỐI PROMPT]**
- Lặp lại mục tiêu chính và câu hỏi.
- Định dạng yêu cầu trả về (JSON, Markdown...).

#### Bước 4: Thực thi và Tự học (Execution & Self-Updating)
- LLM xử lý công việc và trả kết quả.
- Nếu LLM rút ra được một quy luật mới trong quá trình làm việc, nó sẽ gọi công cụ `update_playbook(chương, quy_luật_mới)`.
- Hệ thống tự động nhúng (embed) quy luật này và chèn thêm vào "Quyển sách" (Vector DB), đồng thời cập nhật lại "Mục lục" nếu có Chương mới được tạo ra.
