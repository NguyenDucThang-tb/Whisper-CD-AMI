# Whisper-CD trên AMI: Kaggle T4

Mở `Whisper_CD_AMI_Kaggle.ipynb` trên Kaggle. Bật Internet và Accelerator GPU T4, sau đó chạy các cell theo thứ tự. Notebook clone repository chính thức tại commit `1e8a85fb271fb975cdb5019fce2e727df3ce0b6e`, cài thư viện và tải model Whisper `turbo`.

Mặc định `LIMIT=20` để chạy pilot 20 dòng đầu trên AMI `ihm/test`. Đặt `LIMIT=0` để chạy toàn bộ phần test. Đây là đánh giá trên utterance đã được cắt sẵn, không phải audio cuộc họp dài nguyên vẹn. Các utterance chạy độc lập, không dùng ngữ cảnh giữa các dòng. Với utterance ngắn hơn 7 giây, implementation chính thức tính dịch thời gian theo modulo độ dài audio: khác thiết lập long-form của bài báo.

So sánh AMI dùng cùng model và audio, `language=en`, `temperature=0`, `beam_size=1`, alpha=1, tau=1, SNR=10 dB, shift=7 giây, seed=42. **Đính chính:** `beam_size=1` chọn `BeamSearchDecoder` kích thước 1 trong code Whisper, không phải `GreedyDecoder` như mô tả trước đây; kết quả AMI vẫn là số liệu đã đo với cấu hình đó. Dataset revision cố định `46f28f2503e2ec48f8867a84eef356c70476beab` và kiểm tra revision của audio. Điểm WER được gộp từ tổng substitutions/deletions/insertions và tổng từ reference sau EnglishTextNormalizer của repo; reference rỗng vẫn được giữ để tính insertion. Không dùng kết quả test để điều chỉnh alpha.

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


## Buckeye: thí nghiệm Kaggle T4

- Notebook tự chứa: [`Whisper_CD_Buckeye_Kaggle.ipynb`](Whisper_CD_Buckeye_Kaggle.ipynb).
- Mã đánh giá: [`evaluate_buckeye.py`](evaluate_buckeye.py).
- Dữ liệu: [`alexwengg/buckeye`](https://huggingface.co/datasets/alexwengg/buckeye), manifest revision `81e7fc944f495d5badd226b3fc7cd2697b654ece`, 2.478 mẫu; kiểm tra SHA-256 manifest trước khi chạy. Dataset không cung cấp split test riêng.

Import notebook vào Kaggle, bật Internet và T4, chạy các cell từ trên xuống. `LIMIT=0` (mặc định) chạy toàn bộ manifest; dùng `LIMIT=20` cho smoke test không đại diện. Giữ `alpha=1.0`, `tau=1.0`, SNR 10 dB, shift 7 giây, seed 42. Hai phương pháp chạy ghép cặp trên cùng audio và Whisper Large-v3-Turbo, `temperature=0`, **không đặt beam_size**, do đó sử dụng `GreedyDecoder`. Điều này khác decoder kích thước beam 1 của thí nghiệm AMI ở trên; không xem hai bảng là so sánh có kiểm soát hoàn toàn.

Mỗi cặp transcript được ghi ngay vào checkpoint `.jsonl`; summary `.summary.json` chứa WER corpus và tổng thời gian inference. Tải cả hai file từ các link ở cell cuối trước khi kết thúc session. Nếu Kaggle reset, đưa JSONL vào Kaggle Input và điền `RESTORE_CHECKPOINT` trong cell cấu hình. Resume yêu cầu cùng cấu hình, phiên bản phần mềm và loại GPU. Khi dòng cuối bị gián đoạn, script lưu bản gốc `.bak` rồi bỏ phần dòng chưa hoàn tất; các lỗi ở dòng trước sẽ dừng để kiểm tra.

Transcript chuẩn hóa bằng `whisper_cd.evaluation.normalize`; WER tổng hợp từ substitutions, deletions và insertions chia tổng số từ reference, kể cả insertion khi normalized reference rỗng. Thời gian chỉ gồm inference, không gồm tải model hoặc audio. Manifest và WAV của một số mẫu chênh khoảng 0,2 giây; kết quả ghi cả thời lượng manifest và WAV. Các đoạn được xử lý độc lập, nên kết quả không đánh giá việc truyền ngữ cảnh giữa các đoạn dài. Tham khảo giấy phép phi thương mại của dataset trước khi sử dụng.

Đã kiểm thử CPU bằng model `tiny` trên 3 WAV thật, không phải kết quả Whisper turbo trên T4. Chưa chạy đầy đủ 2.478 mẫu trên Kaggle.

### Xử lý audio không hợp lệ và checkpoint cũ

Revision Buckeye hiện tại có `s1901b_020.wav` là WAV rỗng (0 mẫu), dù manifest ghi 17,05 giây. Mẫu `s1901b_019` đã được chấm trong checkpoint cũ có WAV khoảng 11,16 giây trong khi manifest ghi 24,69 giây; chưa xác định được nguyên nhân lệch. Hai file này không nên âm thầm được xem là dữ liệu hợp lệ.

Code mới tương thích checkpoint cũ. Nó ghi `skipped` khi WAV rỗng hoặc thời lượng WAV lệch manifest quá 0,5 giây; lỗi tải mạng hoặc định dạng sai khác vẫn dừng để kiểm tra. Một mẫu đã chấm trong checkpoint cũ có thời lượng lệch ngưỡng sẽ được giữ nguyên trong JSONL nhưng loại khỏi WER ở `methods` và liệt kê trong `excluded_duration_mismatch_ids`. `methods_all_scored` giữ WER của tất cả các mẫu từng được chấm, kể cả mẫu nghi vấn; không bao gồm mẫu không thể chấm. Ngưỡng thời lượng là kiểm tra chất lượng thận trọng, không chứng minh transcript sai.

`status=complete` nghĩa là đã xử lý hết manifest; xem thêm `processed_samples`, `scored_samples`, `valid_scored_samples`, `skipped_samples` và các ID bị loại. Dùng cùng một tập hợp mẫu khi so sánh baseline và CD.

## Earnings-22: long-form và context trên Kaggle T4

- Notebook: [`Whisper_CD_Earnings22_Kaggle.ipynb`](Whisper_CD_Earnings22_Kaggle.ipynb).
- Script: [`evaluate_earnings22.py`](evaluate_earnings22.py).
- Manifest: [`manifests/earnings22_full_metadata.json`](manifests/earnings22_full_metadata.json).

Notebook dùng cấu hình [`distil-whisper/earnings22`, `full/test`](https://huggingface.co/datasets/distil-whisper/earnings22) tại revision `0a034f9ed86d33a3859d9025d3e621cf243773ab`: 125 bản ghi tiếng Anh dài, có transcript, giấy phép CC-BY-SA-4.0. Bản ghi nguồn được giải mã đầy đủ thành mono 16 kHz và chuyển nguyên vẹn vào pipeline; script không cắt thành các mẫu độc lập. Whisper xử lý audio dài bằng các cửa sổ của chính nó.

Mặc định `SUBSET='quantile13'`: 13 bản ghi chọn **cố định trước theo thứ hạng thời lượng**, khoảng 12,68 giờ theo metadata. Các ID: `4474955`, `4469075`, `4450779`, `4449269`, `4464164`, `4484942`, `4469184`, `4481904`, `4470253`, `4484146`, `4463259`, `4466718`, `4469669`. Đây không phải 13 bản ghi đã xác minh của paper (paper mô tả 13 file/14,3 giờ); không gọi kết quả là tái hiện chính xác bảng paper. `pilot1` chỉ là smoke test trên file ngắn nhất; `all125` chạy đủ 125 file và có thể vượt thời lượng phiên Kaggle.

Mỗi file chạy bốn cấu hình cùng model: `baseline_context`, `cd_context`, `baseline_no_context`, `cd_no_context`. Tất cả dùng Whisper `turbo`, greedy (`temperature=0`, `beam_size=None`), `alpha=1`, `tau=1`, SNR=10 dB, shift=7 giây, seed 42. Bật context là cho phép pipeline dùng văn bản trước; pipeline có thể reset ngữ cảnh trong một số tình huống. Không chọn alpha dựa trên kết quả test. Bốn cấu hình là đối chứng thực nghiệm, không tự chứng minh nguyên nhân từng lỗi.

Bật Internet + T4 trong Kaggle rồi chạy notebook theo thứ tự. Cell cài đặt ghim `jiwer==4.0.0`, phiên bản có trên PyPI. File shard tải vào `/kaggle/temp/earnings22-cache`, có kiểm tra SHA-256, tổng tối đa ~1,9 GB. Model, audio và kết quả Earnings-22 không được tự động commit vào repo. Mỗi khi một **cấu hình của một file** hoàn tất, checkpoint JSONL và summary được cập nhật; một cấu hình đang xử lý dở phải chạy lại từ đầu. Trước khi session kết thúc, tải JSONL và summary qua cell cuối hoặc panel Output. Để resume trong session mới, đưa JSONL vào Kaggle Input và điền `RESTORE_CHECKPOINT` đúng đường dẫn; giữ nguyên subset, alpha, GPU, phiên bản phần mềm và code.

WER corpus tính tổng lỗi / tổng số từ reference sau chuẩn hóa của repo. `paired_conditions` và chênh lệch WER chỉ dùng những file đã hoàn tất **cả 4 cấu hình**; `per_condition_completed` cho biết số lượng riêng khi run còn dang dở. `status=partial` không phải kết quả cho toàn bộ subset. Thời gian inference và RTF không gồm tải, giải mã audio hoặc tải model; thứ tự chạy cố định và không chuẩn hóa warm-up, nên thời gian chỉ mang tính mô tả. Chạy 4 cấu hình trên 12,68 giờ audio có thể mất nhiều giờ; một file dài có thể không hoàn thành trước khi Kaggle hết giờ.

Kiểm thử local: một file Earnings-22 nguyên vẹn (`4474955`, 874,72 giây) đã chạy đủ bốn cấu hình với model `tiny` trên CPU; mã kiểm tra lại transcript, số lỗi, WER và resume thành công. Đây là smoke test kỹ thuật một file, không phải kết quả của `turbo`, không phải kết quả 13 file trên Kaggle và không đủ để kết luận về hiệu quả phương pháp.
