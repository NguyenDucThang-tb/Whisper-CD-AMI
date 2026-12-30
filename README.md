# Whisper-CD trên AMI: Kaggle T4

Mở `Whisper_CD_AMI_Kaggle.ipynb` trên Kaggle. Bật Internet và Accelerator GPU T4, sau đó chạy các cell theo thứ tự. Notebook clone repository chính thức tại commit `1e8a85fb271fb975cdb5019fce2e727df3ce0b6e`, cài thư viện và tải model Whisper `turbo`.

Mặc định `LIMIT=20` để chạy pilot 20 dòng đầu trên AMI `ihm/test`. Đặt `LIMIT=0` để chạy toàn bộ phần test. Đây là đánh giá trên utterance đã được cắt sẵn, không phải audio cuộc họp dài nguyên vẹn. Các utterance chạy độc lập, không dùng ngữ cảnh giữa các dòng. Với utterance ngắn hơn 7 giây, implementation chính thức tính dịch thời gian theo modulo độ dài audio: khác thiết lập long-form của bài báo.

So sánh ghép cặp dùng cùng model và audio, `language=en`, greedy (`temperature=0`, beam size 1), alpha=1, tau=1, SNR=10 dB, shift=7 giây, seed=42. Dataset revision cố định `46f28f2503e2ec48f8867a84eef356c70476beab` và kiểm tra revision của audio. Điểm WER được gộp từ tổng substitutions/deletions/insertions và tổng từ reference sau EnglishTextNormalizer của repo; reference rỗng vẫn được giữ để tính insertion. Không dùng kết quả test để điều chỉnh alpha.

Kết quả JSON trong `/kaggle/working/Whisper-CD-AMI/results/` được lưu sau mỗi cặp inference, gồm audio ID, checksum, reference, hai hypothesis, số lỗi và thời gian. Nếu gặp lỗi kết nối, chạy lại cell với cùng cấu hình để resume. Kaggle không giữ working directory giữa các phiên: lưu file JSON thành Output hoặc tải về rồi đưa lại đúng đường dẫn trước khi resume.

## Kiểm thử local

Smoke test trên CPU đã chạy với Whisper tiny và một tập mẫu rất nhỏ; không suy ra hiệu quả của turbo hay khả năng xử lý long-form. Kiểm thử pytest của repository chính thức: 32 passed, một cảnh báo NumPy; không thay thế chạy Kaggle. Kết quả và log local được bỏ qua trong Git.

Không có kết quả Kaggle/T4 nào được tạo khi chuẩn bị notebook. Máy đích cần tải dữ liệu và model khi chạy. Xem `evaluate_ami.py` để chỉnh phương thức đánh giá; notebook chứa bản sao source độc lập để chạy mà không cần upload thêm file.
