# Vietnamese News Classification

Dự án phân loại tin tiếng Việt bằng TF-IDF với Naive Bayes, Linear SVM, Logistic Regression và PhoBERT.

## PhoBERT

Pipeline mới đọc `dataset/phobert_raw.csv` với các cột `title, content, label`. Dữ liệu được chuẩn hóa khoảng trắng, loại dòng trống và trùng bài, rồi chia 70/15/15 theo nhãn với seed 42. VnCoreNLP RDRSegmenter tách từ tiêu đề và nội dung một lần, lưu vào các tập CSV. PhoBERT nhận cặp văn bản tối đa 256 token và học cả encoder lẫn đầu phân loại. Checkpoint được chọn theo macro F1 trên validation.

## Cài đặt

Dùng Python 3.12 và Java. Cài PyTorch CUDA phù hợp từ https://pytorch.org/get-started/locally/ trước khi cài các thư viện còn lại.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
java -version
```

Trên Windows, tải ba tệp RDRSegmenter từ kho VnCoreNLP chính thức vào đường dẫn không chứa dấu cách. Đặt VNCORE_DIR trỏ tới thư mục đó. Nếu Hugging Face yêu cầu quyền truy cập PhoBERT, đăng nhập bằng tài khoản đã được cấp quyền.

```powershell
$env:VNCORE_DIR = 'C:\vncore_phobert'
New-Item -ItemType Directory -Force "$env:VNCORE_DIR\models\wordsegmenter"
Invoke-WebRequest https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/VnCoreNLP-1.2.jar -OutFile "$env:VNCORE_DIR\VnCoreNLP-1.2.jar"
Invoke-WebRequest https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/models/wordsegmenter/vi-vocab -OutFile "$env:VNCORE_DIR\models\wordsegmenter\vi-vocab"
Invoke-WebRequest https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/models/wordsegmenter/wordsegmenter.rdr -OutFile "$env:VNCORE_DIR\models\wordsegmenter\wordsegmenter.rdr"
hf auth login
python -m src.prepare_phobert_data
python -m src.train_phobert
python -m src.evaluate_phobert
python -m src.predict --text "Nội dung bài báo"
```

Nếu thiếu bộ nhớ GPU, chạy `python -m src.train_phobert --batch-size 4`. Smoke test độc lập dùng `python -m src.train_phobert --epochs 1 --limit 16 --smoke`. Checkpoint đầy đủ nằm ở `models/phobert/best`, kết quả ở `results/phobert`. Các checkpoint và VnCoreNLP tải về không được Git theo dõi mặc định.

## TF-IDF

Pipeline cũ sử dụng `dataset/raw_news.csv` và `dataset/processed_news.csv`. Chạy `python -m src.preprocessing` và `python -m src.train` để huấn luyện lại. Lệnh train ghi đè các file model TF-IDF.

Các tập test TF-IDF và PhoBERT hiện khác nhau do khác dữ liệu và tỷ lệ chia. Cần huấn luyện và đánh giá trên cùng tập test trước khi so sánh trực tiếp. Chưa có kết quả PhoBERT cho đến khi chạy huấn luyện và đánh giá.

## Tài liệu

Nguyen, D. Q., & Nguyen, A. T. (2020). PhoBERT: Pre-trained language models for Vietnamese. Findings of EMNLP 2020, 1037–1042. https://doi.org/10.18653/v1/2020.findings-emnlp.92

https://github.com/VinAIResearch/PhoBERT

## Kết quả PhoBERT trên bộ 20.000 bài

Sau 5 epoch, checkpoint tốt nhất là epoch 5. Train có 14.000 bài, validation và test mỗi tập 3.000 bài.
Validation accuracy đạt 97,43% và macro F1 đạt 0,9743. Test accuracy đạt 97,63% và macro F1 đạt 0,9763.
Kết quả TF-IDF trước đây dùng bộ dữ liệu khác nên chưa thể so sánh trực tiếp.

Checkpoint trong `models/phobert/best` được lưu bằng Git LFS. Cài Git LFS và chạy `git lfs pull` sau khi clone.
Model nền tải về có thể đặt tại `work/phobert_base` để train offline.

