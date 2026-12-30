# Whisper-CD trên AMI: Kaggle T4

Mở `Whisper_CD_AMI_Kaggle.ipynb` trên Kaggle. Bật Internet và Accelerator GPU T4, sau đó chạy các cell theo thứ tự. Notebook clone repository chính thức tại commit `1e8a85fb271fb975cdb5019fce2e727df3ce0b6e`, cài thư viện và tải model Whisper `turbo`.

Mặc định `LIMIT=20` để chạy pilot 20 dòng đầu trên AMI `ihm/test`. Đặt `LIMIT=0` để chạy toàn bộ phần test. Đây là đánh giá trên utterance đã được cắt sẵn, không phải audio cuộc họp dài nguyên vẹn. Các utterance chạy độc lập, không dùng ngữ cảnh giữa các dòng. Với utterance ngắn hơn 7 giây, implementation chính thức tính dịch thời gian theo modulo độ dài audio: khác thiết lập long-form của bài báo.

So sánh ghép cặp dùng cùng model và audio, `language=en`, greedy (`temperature=0`, beam size 1), alpha=1, tau=1, SNR=10 dB, shift=7 giây, seed=42. Dataset revision cố định `46f28f2503e2ec48f8867a84eef356c70476beab` và kiểm tra revision của audio. Điểm WER được gộp từ tổng substitutions/deletions/insertions và tổng từ reference sau EnglishTextNormalizer của repo; reference rỗng vẫn được giữ để tính insertion. Không dùng kết quả test để điều chỉnh alpha.

Kết quả JSON trong `/kaggle/working/Whisper-CD-AMI/results/` được lưu sau mỗi cặp inference, gồm audio ID, checksum, reference, hai hypothesis, số lỗi và thời gian. Nếu gặp lỗi kết nối, chạy lại cell với cùng cấu hình để resume. Kaggle không giữ working directory giữa các phiên: lưu file JSON thành Output hoặc tải về rồi đưa lại đúng đường dẫn trước khi resume.

## Kiểm thử local

Smoke test trên CPU đã chạy với Whisper tiny và một tập mẫu rất nhỏ; không suy ra hiệu quả của turbo hay khả năng xử lý long-form. Kiểm thử pytest của repository chính thức: 32 passed, một cảnh báo NumPy; không thay thế chạy Kaggle. Kết quả và log local được bỏ qua trong Git.

Kết quả Kaggle/T4 cho toàn bộ split test được lưu ở phần dưới. Máy đích cần tải dữ liệu và model khi chạy lại. Xem `evaluate_ami.py` để chỉnh phương thức đánh giá; notebook chứa bản sao source độc lập để chạy mà không cần upload thêm file.

## Kết quả Kaggle: toàn bộ AMI IHM test

Chạy ghép cặp trên Tesla T4 với Whisper Large-v3-Turbo, alpha=1.0 và 12.643 utterance từ 16 cuộc họp (31.253,32 giây audio). Các đoạn được xử lý độc lập, không tái hiện điều kiện long-form của bài báo.

| Phương pháp | WER | Substitutions | Deletions | Insertions | Thời gian inference |
|---|---:|---:|---:|---:|---:|
| Whisper baseline | 17,38% | 4.819 | 7.646 | 3.104 | 3.284,4 giây |
| Whisper-CD | 19,25% | 5.771 | 7.589 | 3.879 | 8.947,8 giây |

Với cấu hình này, Whisper-CD tăng WER khoảng 1,86 điểm phần trăm và mất khoảng 2,72 lần thời gian inference so với baseline. Đây là kết quả thực nghiệm trên AMI IHM test, không phải kết quả từ bài báo hay đánh giá audio dài.

- [Kết quả JSON chi tiết](results/ami_ihm_test_turbo_offset0_limit0.json)
- [Notebook Kaggle đã chạy](runs/ami_ihm_test_turbo_full_kaggle.ipynb)

Số mẫu và WER được kiểm tra lại từ các bản ghi trong JSON; `status=complete`, 12.643 chỉ số dòng duy nhất và không có mẫu bị bỏ qua. Thời gian chỉ gồm inference theo cách đo trong script, không gồm tải model và audio.
