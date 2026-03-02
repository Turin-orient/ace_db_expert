# KIẾN TRÚC HỆ THỐNG: DYNAMIC AI PLAYBOOK
## Mô hình Quản lý Ngữ cảnh Đa tầng cho Agentic AI

---

## 1. Ý tưởng cốt lõi: Quyển sách "Sống" (The Queryable Book)

Thay vì nạp toàn bộ kịch bản/quy luật vào prompt khiến mô hình bị quá tải và suy giảm hiệu suất (hiện tượng **Lost in the Middle**), hệ thống được thiết kế như một **Quyển sách bách khoa toàn thư**.

> Quyển sách này không được đọc từ đầu đến cuối, mà được đọc qua **Mục lục**.

| Thành phần | Vai trò | Kỹ thuật |
|---|---|---|
| **Lời nói đầu (Preface)** | Quy tắc tối quan trọng, bất di bất dịch | Context Caching (KV Cache) |
| **Mục lục (ToC)** | Bộ định tuyến ngữ nghĩa | Semantic Router / small Vector Index |
| **Các Chương (Chapters)** | Cụm quy luật phân loại theo nghiệp vụ | Vector Database (RAG) |

---

## 2. Cấu trúc Lưu trữ — Multi-tier Memory

### Tầng 1: Lời nói đầu (Core Rules & System Instructions)
- **Nội dung**: Định dạng đầu ra, persona AI, quy tắc cấm (không ảo giác, luôn dùng JSON...).
- **Kỹ thuật**: **Context Caching** — tải lên một lần, lưu KV Cache. Mọi request sau dùng lại → giảm chi phí & độ trễ gần bằng 0 cho system prompt.

### Tầng 2: Mục lục Động (The Routing Index)
- **Nội dung**: Danh sách tóm tắt (metadata) về các nhóm nghiệp vụ AI đã học.
  - _Ví dụ_: `Chương 1: Xử lý Credit Facility`, `Chương 2: Equity Issuance`, `Chương 3: Rate Instruments`.
- **Kỹ thuật**: Text thông thường hoặc Vector Index nhỏ. Luôn nằm trong **Working Memory** để AI biết "tìm ở trang nào".

### Tầng 3: Nội dung chi tiết (The Chapters — Persistent Memory)
- **Nội dung**: Các case-study, quy luật logic phức tạp, ví dụ cụ thể.
- **Kỹ thuật**: **Vector Database (RAG)**. Mỗi chương là một Namespace/Collection. Chunking theo từng đoạn quy luật hoàn chỉnh.

---

## 3. Luồng Thực thi Nhiệm vụ (Execution Flow)

```
Task Input
    │
    ▼
┌───────────────────────────────────────┐
│  BƯỚC 1: Routing — Tra cứu Mục lục   │
│  → Agent quét ToC, xác định chương   │
│  → Tạo Search Query nhắm đích        │
└───────────────┬───────────────────────┘
                │
                ▼
┌───────────────────────────────────────┐
│  BƯỚC 2: Retrieval — Đọc trang sách  │
│  → Top-K quy luật từ Vector DB       │
│  → High Signal-to-Noise Ratio        │
└───────────────┬───────────────────────┘
                │
                ▼
┌───────────────────────────────────────┐
│  BƯỚC 3: Context Assembly             │
│  [CACHE]  Core Rules (Preface)        │
│  [ĐẦU]   Goal + Top rules (rank 1,2) │
│  [GIỮA]  Background + rules (rank 3+)│
│  [CUỐI]  Repeat goal + Output format │
└───────────────┬───────────────────────┘
                │
                ▼
┌───────────────────────────────────────┐
│  BƯỚC 4: Execution & Self-Updating   │
│  → LLM thực thi & trả kết quả        │
│  → Gọi update_playbook(chương, rule) │
│  → Embed rule mới → VectorDB         │
│  → Cập nhật ToC nếu có chương mới   │
└───────────────────────────────────────┘
```

---

## 4. Cấu trúc Prompt Tối ưu (Positional Optimization)

Để khắc phục **"Lost in the Middle"**, prompt được cấu trúc:

```
[CONTEXT CACHE]
└─ Core Rules: persona, forbidden rules (loaded from cache)

[ĐẦU PROMPT — Most Attended]
├─ Mục tiêu chính của task hiện tại
└─ Rules/Scenarios QUAN TRỌNG NHẤT (rank 1, 2)

[GIỮA PROMPT — Least Attended]
├─ Thông tin nền, bối cảnh phụ
└─ Rules bổ sung (rank 3, 4, 5)

[CUỐI PROMPT — Highly Attended]
├─ Lặp lại mục tiêu chính + câu hỏi
└─ Output format (JSON, Markdown...)
```

---

## 5. Cơ chế Self-Updating Playbook

```python
# Ví dụ interface
def update_playbook(chapter: str, rule: str):
    embedding = embed(rule)
    vector_db[chapter].upsert(embedding, rule)
    toc.update_if_new_chapter(chapter)
```

### Quy tắc Curator (với DELETE/MERGE/UPDATE):
| Operation | Điều kiện kích hoạt | Hành động |
|---|---|---|
| `ADD` | Rule mới, chưa có rule tương tự | Embed & insert vào chapter |
| `UPDATE` | Rule cũ không còn chính xác | Rewrite embedding |
| `MERGE` | Hai rule có cosine_sim > 0.92 | Gộp thành một rule mạnh hơn |
| `DELETE` | `harmful_count >> helpful_count` | Xóa khỏi VectorDB |

---

## 6. Lợi ích so với kiến trúc hiện tại

| Tiêu chí | Kiến trúc cũ (Append-Only) | Kiến trúc mới (Queryable Book) |
|---|---|---|
| Context size | O(n) — tăng tuyến tính | O(K) — cố định, chỉ Top-K |
| Context Pollution Rate | Lên đến 100% sau 50 samples | Gần 0%, luôn relevant |
| Chi phí token | Tăng vô giới hạn | Cố định qua Cache + RAG |
| Khả năng quên | Cao ("Lost in the Middle") | Thấp (Positional Optimization) |
| Khả năng xóa quy luật sai | Không có | Có (DELETE/MERGE operation) |

---

## 7. Công nghệ đề xuất

| Thành phần | Công nghệ |
|---|---|
| Vector Database | ChromaDB (local) / Pinecone (cloud) |
| Embedding Model | `text-embedding-ada-002` (Azure OpenAI) |
| Context Caching | Azure OpenAI API / Gemini API cache |
| Semantic Router | Custom cosine similarity hoặc LlamaIndex Router |
| Playbook Storage | ChromaDB collections theo chapter |
