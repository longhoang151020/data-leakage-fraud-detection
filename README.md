# Ảnh hưởng của Data Leakage đến độ chính xác và khả năng tổng quát hóa của mô hình Machine Learning

Nghiên cứu thực nghiệm trên bài toán phát hiện giao dịch gian lận. Bộ hồ sơ gồm báo cáo, bài thuyết trình, mã nguồn chạy được và tài liệu kiểm chứng.

| Thư mục | Nội dung |
|---|---|
| `01_Bao_cao/` | `Bao_cao_Data_Leakage.pdf` (67 trang) và mã nguồn LaTeX (`LaTeX/`, biên dịch bằng XeLaTeX). `make_tables.py` sinh lại các bảng từ kết quả trong `03_Ma_nguon/` |
| `02_Thuyet_trinh/` | `Thuyet_trinh_Data_Leakage.pptx` (28 slide, có ghi chú người nói) và `Loi_thuyet_trinh_4_thanh_vien.docx` (lời thoại, phân công 4 người, chuẩn bị hỏi đáp) |
| `03_Ma_nguon/` | Mã nguồn mô-đun (`src/`, `run_experiments.py`, `plot_results.py`, `tests/`), dữ liệu gốc và toàn bộ kết quả (`results/`, 16 hình). Xem `README.md` bên trong |
| `04_Kiem_chung/` | Hướng dẫn kiểm chứng, nhật ký kiểm thử và chạy lại, bảng đối chiếu kết quả, danh sách tài liệu tham khảo có DOI, notebook gốc |

Bắt đầu kiểm chứng từ `04_Kiem_chung/HUONG_DAN_KIEM_CHUNG.md`.

Phân tích khám phá dữ liệu (EDA): xem notebook [`01_eda.ipynb`](04_Kiem_chung/notebooks_goc/01_eda.ipynb) (có sẵn kết quả và hình); các hình EDA dùng trong báo cáo nằm ở [`01_Bao_cao/LaTeX/hinh/`](01_Bao_cao/LaTeX/hinh/).

Tóm tắt khả năng tái lập:

- Chạy lại toàn bộ 585 lần huấn luyện từ đầu cho kết quả **giống hệt** bài nộp ở cả 1.665 dòng kết quả (`doi_chieu_hai_lan_chay.csv`).
- So với notebook gốc: 9/10 kịch bản trùng khớp hoàn toàn; P3 lệch dưới 0,008 AP (`doi_chieu_notebook_goc.csv`).
- 4/4 bài kiểm tra chống rò rỉ đạt (`nhat_ky_kiem_thu.txt`).

Ghi chú: các tài liệu trong thư mục `MarkDown/` của kho mã ban đầu (bàn giao, protocol v1, bộ dữ liệu ULB) đã lỗi thời và không được dùng; hồ sơ này theo README của dự án.
