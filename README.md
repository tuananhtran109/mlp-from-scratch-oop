# Thư viện mạng nơ-ron OOP (`nnlib`) & Nhận diện chữ số viết tay (`digitapp`)

Dự án Bài tập lớn môn **Lập trình Hướng đối tượng (LTHĐT)** xây dựng thư viện mạng nơ-ron đa tầng (Multi-Layer Perceptron) viết từ đầu bằng **Python 3.10+ và NumPy** (không dùng PyTorch, TensorFlow hay scikit-learn), kết hợp ứng dụng **CLI & GUI Tkinter** nhận diện chữ số viết tay trên bộ dữ liệu **MNIST**.

---

## 1. Kiến trúc & Thiết kế nổi bật

- **Kiến trúc 4 tầng một chiều (trên xuống dưới):**
  1. **Giao diện (Presentation):** `digitapp.cli` (`CliApp`) và `digitapp.gui` (`DrawingCanvasView`, `RecognitionPresenter`, `DigitRecognizerApp` theo mẫu **MVP**).
  2. **Ứng dụng (Application):** `ModelController` (UC1–UC4), `TrainController` (UC5), `EvaluateController` (UC6), `RecognitionController` (UC7–UC8).
  3. **Lõi (Core & Domain):** `nnlib.layers`, `nnlib.losses`, `nnlib.initializers`, `nnlib.models`, `nnlib.optim`, `nnlib.training`, `digitapp.data`, `digitapp.metrics`, `digitapp.predictor`.
  4. **Hạ tầng (Infrastructure):** `nnlib.io` (`NpzModelRepository`), `digitapp.config` (`AppConfig`), `digitapp.common.paths` (`resource_path`, `writable_path`), tệp cấu hình `config/config.json` và mô hình `models/`.
- **4 Design Pattern chính:**
  - **Composite** (`Layer`, `Dense`, `Activation`, `Dropout`, `Flatten`, `Sequential`).
  - **Factory** (`LayerFactory`, `OptimizerFactory` dùng registry + decorator; hỗ trợ tự đăng ký lớp mở rộng `LeakyReLU`, `RMSprop`).
  - **Strategy** (`Trainer` kết hợp `IOptimizer` — `SGD`, `Adam`, `RMSprop` — và `ILossFunction` — `MSELoss`, `CrossEntropyLoss`).
  - **Observer** (`Trainer` phát sự kiện tới `ICallback` — `LoggingCallback`, `EarlyStopping`, `CheckpointCallback`, `CsvLoggerCallback`).
- **Quy tắc nghiệp vụ:** Cài đặt đủ 12 quy tắc `R1–R12` (gắn chú thích `# Rule Rn` trong mã nguồn) cùng hệ ngoại lệ thống nhất `NNError` / `AppError`.

---

## 2. Yêu cầu hệ thống & Cài đặt

- **Hệ điều hành:** Windows 10/11, Linux hoặc macOS (lưu ý PyInstaller đóng gói trên chính hệ điều hành sẽ chạy).
- **Python:** Phiên bản `3.10` trở lên (đã kiểm thử trên Python `3.12`).
- **Thư viện phụ thuộc** (xem [requirements.txt](requirements.txt)): `numpy>=1.24.0`, `pillow>=10.0.0`, `pytest>=7.4.0`, `black>=24.0.0`, `ruff>=0.4.0`, `pyinstaller>=6.0.0`.

```powershell
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

Trên Linux/macOS dùng `source .venv/bin/activate` ở bước kích hoạt.

---

## 3. Tải dữ liệu MNIST

Tải 4 tệp MNIST định dạng IDX gốc (`train`/`t10k` images & labels) vào `data/raw/` (thư mục này đã được `.gitignore` loại trừ):

```powershell
python scripts/download_mnist.py
```

Kiểm tra nhanh bộ dữ liệu sau khi tải:

```powershell
python scripts/verify_mnist_subset.py
```

---

## 4. Hướng dẫn sử dụng CLI và GUI

> **Lưu ý:** Khi chạy trực tiếp từ mã nguồn chưa cài đặt package editable, cần trỏ `PYTHONPATH` vào thư mục `src`:
> - **Windows PowerShell:** `$env:PYTHONPATH = "src"`
> - **Linux / macOS:** `export PYTHONPATH=src`

### 4.1. Giao diện dòng lệnh (`python -m digitapp.cli`)

1. **Huấn luyện mô hình (`train` – UC5):**

```powershell
# Huấn luyện theo cấu hình mặc định config/config.json
python -m digitapp.cli train

# Ghi đè nhanh siêu tham số từ dòng lệnh
python -m digitapp.cli train --epochs 10 --batch-size 128 --optimizer adam --lr 0.001 --model-path models/mnist_mlp

# Chuyển sang SGD + momentum không cần sửa code
python -m digitapp.cli train --optimizer sgd --lr 0.1 --momentum 0.9 --epochs 10
```

2. **Đánh giá mô hình trên tập test (`evaluate` – UC6):**

```powershell
python -m digitapp.cli evaluate --model-path models/mnist_mlp --data-dir data/raw
```

3. **Nhận diện chữ số từ tệp ảnh (`predict` – UC8):**

```powershell
python -m digitapp.cli predict tests/fixtures/drawn_digits/0_a_01.png --threshold 0.6
```

*(Thêm `--no-auto-invert` nếu muốn tắt tự động đảo cực màu nền sáng; dùng `--log-file logs/cli.log` để ghi nhật ký ra tệp.)*

### 4.2. Giao diện đồ họa Tkinter (`python -m digitapp.gui` – UC7)

```powershell
python -m digitapp.gui
```

- **Chức năng chính:**
  - Ô vẽ tay `280×280` nền đen nét trắng (độ dày nét `20 px` đồng bộ với `config/config.json`).
  - Nút **Dự đoán** (`Enter`): tiền xử lý theo Rule R10 (cắt khung bao, co về `20×20` giữ tỉ lệ, đặt vào `28×28` theo tâm khối lượng, chuẩn hóa `[0, 1]`), hiển thị ảnh `28×28` sau chuẩn hóa và bảng phân phối xác suất `0–9`.
  - Cảnh báo thân thiện khi canvas trống (**Rule R12**, không chạy `model.forward`) hoặc khi độ tự tin `< 0.6` (`"Không chắc chắn"`, **Rule R11**).
  - Nút **Mở ảnh...** (`Ctrl+O`) để nhận diện tệp ảnh ngoài; nút **Xóa** (`Esc`) để làm sạch khung vẽ.

### 4.3. Giao diện ứng dụng (GUI)

Khi khởi chạy `python -m digitapp.gui` (hoặc tệp thực thi `digitapp_gui.exe`), cửa sổ hiển thị 2 vùng trực quan:
- **Bên trái:** Khung vẽ `280×280` cùng các nút *Dự đoán (Enter)*, *Xóa (Esc)* và *Mở ảnh... (Ctrl+O)*.
- **Bên phải:** Chữ số dự đoán lớn kèm mức độ tự tin (%), ảnh xem trước `28×28` đã căn tâm khối lượng và biểu đồ thanh xác suất 10 lớp `0–9`.
- **Thanh trạng thái đáy cửa sổ:** Hiển thị mô hình đang nạp, ngưỡng tin cậy và thông báo cảnh báo tức thời.

*(Ảnh chụp màn hình minh họa được đính kèm trong báo cáo tổng kết và thư mục phát hành.)*

---

## 5. Kiểm thử & Chuẩn mã nguồn

Chạy toàn bộ bộ kiểm thử tự động (hoạt động hoàn toàn offline qua `tests/fixtures/` và `tests/fakes/`, gồm kiểm thử đơn vị `T01–T24`, tích hợp `I1/I2`, đồng bộ UML và mở rộng; hiện **300 test pass**):

```powershell
pytest -v
```

Kiểm tra quy chuẩn mã nguồn bằng `ruff`, `black` và thống kê đóng góp Git (đã chuẩn hóa tên tác giả qua `.mailmap`):

```powershell
ruff check .
black --check .
git shortlog -sn
```

---

## 6. Đóng gói tệp thực thi (PyInstaller)

Ứng dụng sử dụng `resource_path()` cho tài nguyên đóng gói (`config/`, `models/`) và `writable_path()` để ghi nhật ký ra cạnh tệp thực thi (an toàn với chế độ `--onefile`).

```powershell
# Đóng gói thành một tệp thực thi duy nhất (dist/digitapp_gui.exe)
python scripts/build_exe.py --mode onefile --name digitapp_gui

# Bản dự phòng dạng thư mục giải nén sẵn (dist/digitapp_gui_onedir/)
python scripts/build_exe.py --mode onedir --name digitapp_gui_onedir
```

- Khi khởi chạy từ bản đóng gói trên máy không cài Python, tệp `digitapp_gui.exe` tự nạp sẵn `config/config.json` và mô hình `models/mnist_mlp`, đồng thời ghi log vào thư mục `logs/` nằm cùng cấp với tệp `.exe`.
- Bản phát hành khuyến nghị gồm: `dist/digitapp_gui.exe` (kèm bản dự phòng `dist/digitapp_gui_onedir/`), `models/`, một vài ảnh mẫu và `README.md`.

---

## 7. Cấu trúc thư mục dự án

```text
mlp-from-scratch-oop/
├── config/
│   └── config.json                 # Cấu hình dữ liệu, kiến trúc MLP, huấn luyện và GUI
├── data/
│   └── raw/                        # Chứa dữ liệu MNIST IDX (không commit)
├── docs/
│   ├── report/                     # Kết quả thực nghiệm E1–E5 và E6 (JSON/Markdown)
│   └── uml/                        # Sơ đồ lớp UML (46/66 lớp) & 4 sơ đồ tuần tự (A + B)
├── models/
│   ├── mnist_mlp.json              # Cấu trúc mô hình MLP đã huấn luyện
│   └── mnist_mlp.npz               # Trọng số mô hình (đạt 98.04% trên tập test)
├── scripts/
│   ├── build_exe.py                # Đóng gói PyInstaller (--onefile / --onedir)
│   ├── collect_drawn_digits.py     # Công cụ Tkinter thu thập bộ ảnh chữ số vẽ tay
│   ├── download_mnist.py           # Tải bộ dữ liệu MNIST IDX an toàn
│   ├── make_idx_sample.py          # Tạo tệp IDX mẫu 10 ảnh cho test offline
│   ├── make_mnist_tiny.py          # Tạo tập mnist_tiny.npz (200 ảnh)
│   ├── run_experiment_e6.py        # Chạy thực nghiệm E6 trên 100 ảnh vẽ tay
│   ├── run_experiments.py          # Chạy thực nghiệm siêu tham số E1–E5
│   └── verify_mnist_subset.py      # Kiểm tra đọc và thống kê tập dữ liệu MNIST
├── src/
│   ├── nnlib/                      # Phân hệ lõi thư viện mạng nơ-ron
│   │   ├── exceptions.py           # Hệ ngoại lệ NNError
│   │   ├── gradcheck.py            # Kiểm tra gradient sai phân trung tâm
│   │   ├── tensor.py               # Tensor và Parameter
│   │   ├── initializers/           # IInitializer, He, Xavier, Zeros
│   │   ├── layers/                 # Layer, Dense, Activations, Dropout, Flatten, LeakyReLU, Sequential, Factory
│   │   ├── losses/                 # ILossFunction, MSELoss, CrossEntropyLoss
│   │   ├── models/                 # ModelBuilder, IModelRepository
│   │   ├── io/                     # NpzModelRepository
│   │   ├── optim/                  # IOptimizer, SGD, Adam, RMSprop, OptimizerFactory
│   │   └── training/               # Trainer, TrainingHistory, ICallback, Callbacks, CsvLoggerCallback
│   └── digitapp/                   # Phân hệ ứng dụng nhận diện chữ số
│       ├── exceptions.py           # AppError, DataFormatError, EmptyCanvasError
│       ├── common/paths.py         # resource_path() và writable_path()
│       ├── config/app_config.py    # Đọc và kiểm tra config/config.json
│       ├── data/                   # IDataset, MnistDataset, DataLoader, Transforms, Preprocessor
│       ├── metrics/                # accuracy và ConfusionMatrix
│       ├── predictor.py            # Predictor và Prediction (Rule R11)
│       ├── controllers/            # Model, Train, Evaluate, RecognitionController
│       ├── cli/                    # Giao diện dòng lệnh train / evaluate / predict
│       └── gui/                    # Giao diện Tkinter theo mẫu MVP
├── tests/
│   ├── fakes/                      # FakeLayer, FakeLoss, FakeSequential
│   ├── fixtures/                   # mnist_tiny.npz, idx_sample/, drawn_digits/ (100 ảnh a + b)
│   ├── integration/                # Kiểm thử tích hợp (I1, I2, XOR, MNIST smoke)
│   └── unit/                       # Kiểm thử đơn vị (T01–T24, kiến trúc, đồng bộ UML, mở rộng)
├── .mailmap                        # Chuẩn hóa định danh tác giả cho git shortlog
├── CONTRIBUTING.md                 # Quy ước lập trình, Git và 5 interface hợp đồng
├── pyproject.toml                  # Cấu hình pytest, ruff, black
├── requirements.txt                # Danh sách thư viện phụ thuộc
└── README.md
```

---

## 8. Tóm tắt kết quả thực nghiệm (E1–E6)

Mô hình kiến trúc mục tiêu `784 → 128 (ReLU, Dropout 0.2) → 64 (ReLU) → 10 (Softmax)`:
- **Mô hình baseline lưu trong `models/mnist_mlp`:** Đạt **98.04%** trên tập kiểm thử MNIST (10.000 ảnh).
- **Bảng kết quả thực nghiệm siêu tham số E1–E5** (chi tiết xem [experiments_summary.md](docs/report/experiments_summary.md)):
  - **E1 (Baseline chuẩn, Adam `lr=1e-3`, 15 epochs):** Test accuracy **97.72%**, vượt mốc 95% val sau 2 epoch.
  - **E2 (So sánh Optimizer):** `Adam` (**97.72%**, epoch 2 đạt ≥ 95%), `SGD + momentum=0.9` (**97.53%**, epoch 1 đạt ≥ 95%), `SGD` thường (**97.43%**, epoch 4 đạt ≥ 95%).
  - **E3 (Dropout):** `0.0` (test **97.86%**, gap +2.01%), `0.2` (test **97.72%**, gap +0.66%), `0.5` (test **97.16%**, gap -1.53%).
  - **E4 (Độ sâu mạng):** 1 lớp ẩn `784-128-10` (**97.96%**, 0.84 s/epoch) vs 2 lớp ẩn `784-128-64-10` (**97.72%**, 1.00 s/epoch).
  - **E5 (Learning rate Adam):** `1e-2` (**96.84%**), `1e-3` (**97.72%**), `1e-4` (**96.33%**).
- **Thực nghiệm E6 trên 100 ảnh vẽ tay tự thu thập (`a`: 50, `b`: 50)** (chi tiết xem [e6_drawn_digits_summary.md](docs/report/e6_drawn_digits_summary.md)):
  - Có dịch tâm khối lượng (`center_by_mass=True`, Rule R10): **87.00%** (87/100; nhóm tự tin ≥ 0.60 đạt **90.43%**).
  - Không dịch tâm khối lượng (`center_by_mass=False`): **69.00%** (69/100) — chênh lệch **+18.00%**, chứng minh bước căn tâm khối lượng quyết định độ chính xác khi nhận diện nét vẽ tay.

---

## 9. Tác giả & Phân công

- **Trần Tuấn Anh (Người A):** Phân hệ lõi `nnlib` (`Tensor`, `Parameter`, `Layer`, `Dense`, `Activation`, `Dropout`, `Sequential`, `LayerFactory`, `ModelBuilder`, `ILossFunction`, `NpzModelRepository`, `GradientChecker`), bài mở rộng (`LeakyReLU`, `Flatten`), `ModelController` (UC1–UC4), 50 ảnh vẽ tay (`a`), kiểm thử tích hợp I1/I2, thực nghiệm E1–E5, sơ đồ lớp UML (tổng thể + phân hệ) và 2 sơ đồ tuần tự phân hệ A.
- **Nguyễn Minh Hà (Người B):** Phân hệ tối ưu, huấn luyện và ứng dụng (`IOptimizer`, `SGD`, `Adam`, `OptimizerFactory`, `Trainer`, `ICallback`, `EarlyStopping`, `MnistDataset`, `DataLoader`, `DigitPreprocessor`, `Metrics`, `AppConfig`, `Predictor`, `Train/Evaluate/RecognitionController`, CLI, GUI MVP), bài mở rộng (`RMSprop`, `CsvLoggerCallback`), 50 ảnh vẽ tay (`b`), thực nghiệm E6, 2 sơ đồ tuần tự phân hệ B, đóng gói PyInstaller và `README.md`.
