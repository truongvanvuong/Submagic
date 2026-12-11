# Chạy Submagic chủ yếu trên Google Colab

## Những thay đổi

- RapidOCR bật CUDA riêng cho detector, classifier và recognizer bằng đúng API `rapidocr_onnxruntime`.
- Notebook kiểm tra provider của **session thật** qua `/api/health`. Nếu bất kỳ mô hình OCR nào chuyển về CPU, Colab báo lỗi khởi động thay vì tiếp tục chạy chậm.
- Code, video upload, SQLite, ảnh crop, model và file xuất chạy tại `/content/submagic-runtime`. Google Drive dùng để khôi phục và sao lưu.
- Luồng sao lưu riêng chạy mỗi 60 giây, chỉ chép các file mới/thay đổi. SQLite dùng online backup, bao gồm dữ liệu đã commit trong WAL; không chép trực tiếp file database đang mở.
- Đường dẫn video và file xuất trong **bản database sao lưu** được đổi về Drive; lúc khôi phục được đổi sang workspace mới. Database đang chạy giữ đường dẫn cục bộ.
- Pin RapidOCR `1.4.4`, ONNX Runtime GPU `1.23.2`, PyTorch `2.8.0`, torchvision `0.23.0` và OpenCV headless `4.11.0.86` trong môi trường Colab Python 3.11. Bỏ các bản CPU ONNX và GUI OpenCV bị kéo vào gián tiếp để tránh hai distribution ghi chung một module. Các thư viện CUDA/cuDNN được cài cùng ONNX Runtime và nạp trước khi tạo session. [Hướng dẫn ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## Cách sử dụng

1. Đưa notebook và **toàn bộ thay đổi mã** lên repo GitHub mà `GIT_REPO` trỏ tới. Riêng notebook mới không đủ: cần cả `scripts/colab_runtime.py`, `scripts/check_stt_runtime.py`, `backend/app/services/whisper_cache.py` cùng các thay đổi backend/frontend đi kèm.
2. Mở `Submagic_Colab_T4.ipynb` mới trên Colab, chọn **Runtime → Change runtime type → T4 GPU**.
3. Chạy **Bước 1**. `PROJECT_DIR` vẫn là thư mục lưu bền vững trên Drive như trước. Dữ liệu dự án cũ trong `backend/data` được khôi phục tự động.
4. Chờ dòng `OCR thực sự bật CUDA`. Cả `text_det`, `text_cls`, `text_rec` phải có `CUDAExecutionProvider` đứng đầu. Sau đó mở link web.
5. Upload video bằng ứng dụng, chọn ngôn ngữ **Tiếng Trung** và engine **Tự động** hoặc **RapidOCR**.
6. Khi kết thúc, chạy **Bước 3: Dừng & Sao lưu** trước khi ngắt runtime. **Bước 2: Sao lưu ngay** lưu dữ liệu mà vẫn để server chạy.

Chạy lại Bước 1 trong cùng VM giữ dữ liệu cục bộ mới nhất, sao lưu trước khi khởi động lại server và không khôi phục đè bản Drive cũ lên công việc mới. Một thư mục Drive chỉ nên có một phiên Colab đang ghi dữ liệu.

Video đã nằm trong `PROJECT_DIR/backend/data/projects` cũng được chuyển sang ổ cục bộ. Video tạo dự án bằng đường dẫn bên ngoài thư mục dữ liệu vẫn dùng vị trí gốc; nên upload qua ứng dụng để đưa video đó vào workspace.

## Không thấy link mở ứng dụng

Nếu chỉ hiện link `*.colab.dev`, hãy thử mở link đó bằng tài khoản Google đang chạy notebook. Đây cũng là link vào ứng dụng qua proxy của Colab. Link công khai `*.trycloudflare.com` do Cloudflare cấp riêng.

Log `quick tunnel provisioning failed with status 429: [10000] Tunnelstore request failed` nghĩa là Cloudflare từ chối yêu cầu tạo Quick Tunnel. Backend và GPU có thể đã sẵn sàng dù chưa có link công khai. Không nhầm lỗi cấp tunnel này với giới hạn số request của ứng dụng khi tunnel đã chạy.

Notebook mới nhận diện lỗi 429 ngay, báo nguyên nhân và giữ server/sao lưu hoạt động. Ô **🔗 Tạo lại link ứng dụng** chỉ kiểm tra hoặc tạo lại tunnel, không khởi động lại backend, model hay dữ liệu. Sau 429, notebook yêu cầu chờ tối thiểu 60 giây; nếu tiếp tục bị giới hạn thì tăng thời gian chờ lên tối đa 10 phút. Hết thời gian chờ không bảo đảm Cloudflare đã bỏ giới hạn. Không chạy lại liên tục Bước 1 để xin link mới.

Khi chạy lại Bước 1 trong cùng kernel, tunnel còn sống và dùng cùng port được giữ lại, giúp tiếp tục dùng link cũ. Nếu tunnel thực sự chết hoặc đổi port, notebook mới tạo tunnel khác. **Bước 3: Dừng & Sao lưu** vẫn đóng tunnel khi kết thúc phiên.

Nếu cần chẩn đoán, chạy `!tail -n 60 /tmp/cloudflared.log` trong một ô mã Colab. Nhật ký backend `/tmp/submagic_backend.log` và nhật ký tunnel là hai tệp riêng. [Tài liệu Quick Tunnels của Cloudflare](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

## Giữ chất lượng và tương thích local

Không thay đổi FPS mặc định trên giao diện, crop đầu vào, mô hình PP-OCRv5 khi có sẵn, ngưỡng độ tin cậy, biểu quyết nhiều frame, phục hồi chữ bị cắt, chống gộp nhầm câu hoặc căn thời gian PTS. Không thêm FP16 hay lượng tử hóa mô hình.

Chạy local vẫn dùng cấu hình CPU/GPU được phát hiện và giới hạn số luồng hiện có. `SUBMAGIC_REQUIRE_OCR_CUDA=1` chỉ được bật bởi notebook; local không cần GPU để khởi động. Nếu muốn hạ số luồng khi chạy local, có thể đặt `SUBMAGIC_OCR_THREADS=2` và `SUBMAGIC_FFMPEG_THREADS=2` trước khi khởi động. Việc này không đổi tham số chất lượng nhưng có thể tăng thời gian xử lý.

## Xem video mượt khi đường truyền Colab chậm

Ngay sau khi upload, trình phát dùng tệp gốc đã chọn trên máy. Video xem trước không cần tải ngược từ Colab qua tunnel. OCR/STT vẫn xử lý video đã upload trên Colab; không nén lại video hoặc thay đổi chất lượng đầu vào.

Với dự án mở lại từ lịch sử hoặc sau khi tải lại trang, bấm **Chọn video gốc trên máy** dưới trình phát và chọn đúng tệp đã upload. Thao tác này chỉ đổi nguồn xem trước, không upload lại hay tạo dự án mới. Ứng dụng kiểm tra dung lượng tệp để phát hiện chọn nhầm và giữ vị trí/phát hoặc tạm dừng khi đổi nguồn. Chọn **Xem từ máy chủ** nếu muốn dùng lại bản trên Colab.

Nếu vẫn xem từ máy chủ, dòng **Đang tải video…** cho biết trình phát đang chờ dữ liệu. Việc có GPU T4 không bảo đảm tốc độ truyền video qua tunnel về trình duyệt.

Kiểm thử trình duyệt (yêu cầu Node.js 20 trở lên, FFmpeg và Chromium của Playwright):

```bash
cd frontend
npm install
npx playwright install chromium
npm run test:video
```

Có thể đặt `SUBMAGIC_TEST_VIDEO` thành đường dẫn video mẫu H.264 MP4 dài 12 giây, kích thước 640×360 để bỏ qua bước tạo fixture bằng FFmpeg. `PLAYWRIGHT_BROWSER_PATH` cho phép dùng Chromium/Edge có sẵn. Các bài kiểm thử chặn đường tải video từ máy chủ, kiểm tra phát từ tệp gốc, mở lại dự án, giữ vị trí tua, từ chối tệp sai dung lượng và giải phóng object URL cũ.

## Nhớ Gemini API key qua các lần chạy

Key nhập trong giao diện hiện được lưu trong localStorage của trình duyệt theo tên miền. Mỗi phiên tunnel Colab thường có tên miền mới, nên ô key trên link mới sẽ trống dù dữ liệu ở link cũ vẫn còn. [Phạm vi localStorage](https://developer.mozilla.org/en-US/docs/Web/API/Window/localStorage)

Thiết lập một lần trên Colab:

1. Mở notebook mới và chọn **🔑 Secrets** ở thanh bên trái.
2. Thêm Secret có tên chính xác **`GEMINI_API_KEY`**, điền Gemini API key của bạn.
3. Bật **Notebook access** cho Secret này.
4. Chạy **Bước 1**. Khi thấy `Đã nạp Gemini API key từ Colab Secrets`, có thể để trống ô key trong ứng dụng web.

Notebook đọc Secret bằng `google.colab.userdata.get`, theo [hướng dẫn của Google](https://colab.research.google.com/github/google/generative-ai-docs/blob/main/site/en/gemini-api/docs/get-started/rest.ipynb). Key được truyền vào môi trường backend mỗi lần khởi động; không ghi vào mã notebook, Git hoặc bản sao lưu dữ liệu. Nếu mở một bản notebook khác, cần kiểm tra lại quyền **Notebook access** cho bản đó.

Key nhập trực tiếp trên web được ưu tiên cho yêu cầu đó; nếu ô trống, backend dùng key từ Colab Secrets/biến môi trường, sau đó đến `backend/.env` đã khôi phục từ Drive. Khi Secret thiếu, trống, chưa cấp quyền hoặc hết thời gian đọc, notebook báo hướng xử lý và vẫn cho phép dùng Whisper/OCR local. Đổi Secret rồi chạy lại Bước 1 để backend nhận key mới.

Mã local vẫn dùng key nhập trên web hoặc `GEMINI_API_KEY`/`backend/.env` như trước. Lưu key trên web không tự tạo Colab Secret; cần thiết lập trong thanh **🔑 Secrets** một lần.

## Whisper/STT trên T4

Notebook pin Faster-Whisper `1.2.1`, CTranslate2 `4.8.4` và cài cuBLAS CUDA 12, cuDNN 9. `LD_LIBRARY_PATH` được thiết lập trong môi trường **trước khi khởi động Python backend**, bao gồm cả thư viện con cuDNN mà Whisper nạp khi suy luận. Bước 1 kiểm tra thư viện và khả năng FP16 của CTranslate2 trước khi mở server.

Một lỗi đã gặp trên Colab là `Unsupported model binary version ... v774843950`: `model.bin` chỉ có 79 byte, chứa `../../blobs/...` thay vì weights. Backend tự nhận diện đúng dạng liên kết cache bị biến thành file văn bản, tìm weights còn sẵn hoặc tải lại riêng `model.bin` ở cùng revision. Bản liên kết lỗi được giữ lại để chẩn đoán. Cache model hợp lệ trên local không bị ghi lại; tham số nhận dạng và chia phụ đề giữ nguyên.

Khi chọn model có cache hỏng, lần chạy đầu có thể cần tải lại weights; các lần sau dùng cache đã sửa. Sao lưu Drive chép nội dung weights của symlink, và lần khôi phục sau dùng file nhị phân đầy đủ.

REST và WebSocket trên Colab cùng dùng tên miền HTTPS của tunnel (`wss://.../api/jobs/ws/...`), nên giao diện nhận tiến độ và thông báo lỗi backend. Khi kết nối lại, giao diện nhận thông báo gần nhất còn trong bộ nhớ server; thông báo này không tồn tại qua lần khởi động lại backend.

Để kiểm tra suy luận thật trên T4 mà không dùng video cá nhân, chạy ô Python sau **sau Bước 1** trong notebook mới (đổi `tiny` nếu muốn kiểm tra model khác):

```python
subprocess.run(
    [str(venv_py), str(proj_path / "scripts/check_stt_runtime.py"),
     "--model", "tiny", "--cache-dir", str(runtime_data / "models/whisper"),
     "--repair-cache"],
    cwd=str(proj_path / "backend"), env=env, check=True,
)
```

`"device": "cuda"`, `"compute_type": "float16"`, `"inference": "passed"` xác nhận đã chạy bộ sinh kết quả Whisper trên GPU, không chỉ kiểm tra `nvidia-smi`. Lệnh có thể tải model được chọn nếu chưa có. Chạy local có thể kiểm tra bằng `python scripts/check_stt_runtime.py --device cpu --model tiny --cache-dir backend/data/models/whisper --offline`.

Nếu cần đọc log Colab, tạo một **ô mã trên Colab** và chạy `!tail -n 100 /tmp/submagic_backend.log`. Dấu `!` là cú pháp notebook; terminal Bash/WSL dùng `tail` không có dấu `!`, và không đọc được log của máy Colab từ máy local.

## Sao lưu và xử lý lỗi

Ổ `/content` bị xóa khi VM Colab kết thúc. Tự động sao lưu chạy định kỳ, không bảo đảm khoảng mất dữ liệu tối đa đúng 60 giây vì còn thời gian chép file và tình trạng kết nối Drive. Nếu Drive lỗi, notebook in `Drive backup FAILED`, giữ dữ liệu cục bộ và thử lại ở chu kỳ sau. Có thể chạy Bước 2 thủ công khi Drive hoạt động trở lại.

Sao lưu không tự xóa file cũ trên Drive. Xóa một dự án khỏi ứng dụng xóa bản đang chạy; bản sao file cũ có thể vẫn chiếm dung lượng Drive, nhưng database sao lưu phản ánh danh sách dự án hiện tại. Model và video không đổi không được chép lại ở mỗi chu kỳ.

Nếu khởi động lỗi CUDA, đọc `/tmp/submagic_backend.log`. Dòng `GPU sẵn sàng: Tesla T4` chỉ kiểm tra phần cứng; dòng `RapidOCR actual session providers` và trường `ocr_providers` mới kiểm tra cấu hình session OCR. Thử chạy lại Bước 1; fingerprint thư viện bảo đảm venv của notebook cũ được cập nhật một lần.

## Kiểm chứng

Chạy kiểm thử trong môi trường backend đã cài đủ phụ thuộc:

```bash
python -m pytest backend/tests/test_ocr_runtime.py backend/tests/test_colab_runtime.py backend/tests/test_stt_colab_runtime.py backend/tests/test_whisper_cache_repair.py -q
```

Các kiểm thử kiểm tra cấu hình qua parser thật của RapidOCR, phát hiện CPU fallback, đọc provider của cả ba mô hình, khôi phục đường dẫn, sao lưu WAL, chạy lại notebook và phục hồi sau lỗi Drive. Có thêm kiểm thử ONNX CPU thật so sánh đầu ra chữ Trung với cách khởi tạo cũ; bài này bỏ qua nếu thiếu model/font tùy chọn.

Để đo hiệu quả trên T4, dùng lại cùng video 4 phút, ROI, FPS và tùy chọn lưu crop của lần chạy trước. Ghi thời gian ở thông báo `Hoàn tất Hardsub OCR`, số câu phụ đề và so sánh SRT với bản local. Thời gian cài môi trường, tải model và build giao diện được tách khỏi thời gian OCR. Không có số liệu tăng tốc T4 cho đến khi chạy lại video trên Colab.
