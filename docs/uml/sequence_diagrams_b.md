# Sơ đồ tuần tự phân hệ B (Khớp trace chạy thực tế mức `DEBUG` / `INFO`)

Hai sơ đồ dưới đây mô tả luồng gọi hàm thực tế của phân hệ huấn luyện và ứng dụng (phân hệ B), đối chiếu trực tiếp với thứ tự gọi phương thức và nhật ký `logging` mức `DEBUG` / `INFO` khi chạy trên mã nguồn thật.

---

## Sơ đồ tuần tự (3): Một bước huấn luyện với `TrainController`, `Trainer`, `IOptimizer` và `ICallback` (UC5)

Mô tả luồng điều phối ca sử dụng UC5: `TrainController.train` nạp cấu hình, tách tập train/val (`MnistDataset.split`, Rule R9), dựng mô hình qua `ModelController`, tạo thuật toán tối ưu qua `OptimizerFactory` (Factory/Strategy), chạy vòng lặp huấn luyện trong `Trainer.fit` kèm phát sự kiện Observer (`LoggingCallback`, `EarlyStopping`, Rule R8) và lưu mô hình kết quả.

```mermaid
sequenceDiagram
    autonumber
    actor Caller as CliApp / Người dùng
    participant TC as TrainController
    participant DS as MnistDataset
    participant DL as DataLoader
    participant MC as ModelController
    participant OF as OptimizerFactory
    participant TR as Trainer
    participant Seq as Sequential
    participant Loss as ILossFunction
    participant Opt as IOptimizer
    participant LogCB as LoggingCallback
    participant ESCB as EarlyStopping

    Caller->>TC: train(config, overrides)
    TC->>TC: load_app_config & _apply_overrides
    TC->>DS: from_idx(img_p, lbl_p)
    TC->>DS: split(val_ratio, seed) [Rule R9]
    DS-->>TC: train_ds, val_ds
    TC->>DL: DataLoader(train_ds, shuffle=True, seed)
    TC->>DL: DataLoader(val_ds, shuffle=False)

    TC->>MC: build_model(cfg)
    MC-->>TC: model (Sequential)
    Note right of MC: INFO digitapp.controllers.model_controller:<br/>UC1 build_model thành công

    TC->>OF: from_config(cfg.optimizer_config)
    OF-->>TC: optimizer (SGD / Adam / RMSprop)

    TC->>TR: Trainer(model, loss_fn, optimizer, callbacks)
    TC->>TR: fit(train_loader, epochs, val_loader)
    activate TR
    TR->>LogCB: on_train_begin(begin_logs)
    Note right of LogCB: INFO digitapp.training:<br/>Bắt đầu huấn luyện (epochs=...)
    TR->>ESCB: on_train_begin(begin_logs)

    loop Mỗi epoch (1..epochs)
        TR->>Seq: train()
        loop Mỗi mini-batch từ train_loader
            TR->>Opt: zero_grad(params)
            TR->>Seq: forward(x_tensor)
            Seq-->>TR: y_pred
            TR->>Loss: forward(y_pred, y_tensor)
            Loss-->>TR: loss_val
            TR->>Loss: backward()
            Loss-->>TR: grad_loss (đã chia N)
            TR->>Seq: backward(grad_loss)
            TR->>Opt: step(params) [Rule R7]
        end

        TR->>TR: evaluate(val_loader)
        TR->>Seq: eval()
        TR->>Seq: forward(val_x) -> loss.forward(...)
        TR->>TR: history.record(epoch_logs)

        TR->>LogCB: on_epoch_end(epoch, epoch_logs)
        Note right of LogCB: INFO digitapp.training:<br/>Epoch k: train_loss=..., val_loss=...
        TR->>ESCB: on_epoch_end(epoch, epoch_logs) [Rule R8]
        opt Khi val_loss không giảm đủ patience
            ESCB->>TR: request_stop()
            ESCB->>Seq: load_state_dict(best_weights)
        end
    end

    TR->>LogCB: on_train_end(end_logs)
    Note right of LogCB: INFO digitapp.training:<br/>Kết thúc huấn luyện (...)
    TR->>ESCB: on_train_end(end_logs) [khôi phục best_weights nếu cần]
    TR-->>TC: history
    deactivate TR

    TC->>MC: save_model(model, target_path)
    Note right of MC: INFO digitapp.controllers.model_controller:<br/>UC4 save_model đã lưu mô hình
    TC-->>Caller: dict(model, history, final_metrics)
```

---

## Sơ đồ tuần tự (4): Vẽ tay → tiền xử lý → dự đoán trên GUI theo mẫu MVP (UC7)

Mô tả luồng tương tác trên giao diện Tkinter: `DrawingCanvasView` chuyển tiếp sự kiện nhấn Dự đoán tới `RecognitionPresenter` (mẫu MVP), gọi `RecognitionController.recognize_drawing` để tiền xử lý bằng `DigitPreprocessor` (Rule R10 / R12) và suy luận bằng `Predictor` (Rule R11) rồi cập nhật lại giao diện.

```mermaid
sequenceDiagram
    autonumber
    actor User as Người dùng
    participant View as DrawingCanvasView
    participant Pres as RecognitionPresenter
    participant Ctrl as RecognitionController
    participant Prep as DigitPreprocessor
    participant Pred as Predictor
    participant Seq as Sequential

    User->>View: Vẽ nét lên canvas 280x280 và nhấn Dự đoán
    View->>Pres: on_predict_drawing()
    activate Pres
    Note right of Pres: DEBUG digitapp.gui.presenter:<br/>RecognitionPresenter: nhận sự kiện dự đoán nét vẽ.

    Pres->>View: get_canvas_image()
    View-->>Pres: image (PIL 280x280)

    Pres->>Ctrl: recognize_drawing(image, auto_invert=False)
    activate Ctrl
    Note right of Ctrl: DEBUG digitapp.controllers.recognition_controller:<br/>RecognitionController(UC7): tiền xử lý nét vẽ

    Ctrl->>Prep: process_to_2d(image, center_by_mass, auto_invert)
    activate Prep

    alt Ảnh có nét mực hợp lệ
        Note right of Prep: Cắt khung bao, co cạnh dài=20,<br/>đặt 28x28 theo tâm khối lượng, chuẩn hóa [0,1] [Rule R10]
        Note right of Prep: DEBUG digitapp.data.preprocessor:<br/>DigitPreprocessor(R10): bbox=(...), shift=(...)
        Prep-->>Ctrl: img_2d (28x28 float32)
        deactivate Prep

        Ctrl->>Pred: predict(vector 1x784)
        activate Pred
        Pred->>Seq: eval()
        Pred->>Seq: forward(input_tensor)
        Seq-->>Pred: probs (1x10)
        Note right of Pred: Kiểm tra max(probs) >= threshold [Rule R11]<br/>DEBUG digitapp.predictor: Predictor(R11): digit=...
        Pred-->>Ctrl: Prediction
        deactivate Pred

        Note right of Ctrl: DEBUG digitapp.controllers.recognition_controller:<br/>RecognitionController(UC7): digit=... confidence=...
        Ctrl-->>Pres: RecognitionResult(is_empty=False)
        Pres->>View: show_result(result)
        Pres->>View: set_status(result.message)
    else Canvas trống (tổng cường độ <= ngưỡng) [Rule R12]
        Prep--xCtrl: raise EmptyCanvasError
        Note right of Ctrl: DEBUG digitapp.controllers.recognition_controller:<br/>RecognitionController(R12): canvas trống, bỏ qua suy luận.
        Ctrl-->>Pres: RecognitionResult(is_empty=True)
        Pres->>View: show_warning(result.message)
        Pres->>View: set_status(result.message)
    end

    deactivate Ctrl
    deactivate Pres
```

---

## Nhật ký đối chiếu mức `DEBUG` / `INFO` (Kết quả chạy thực tế)

### A. Trace chạy thực tế cho Sơ đồ (3) (`TrainController.train`)

```text
INFO digitapp.controllers.model_controller: UC1 build_model thành công: 2 lớp, 2 tham số.
INFO digitapp.training: Bắt đầu huấn luyện (epochs=2).
INFO digitapp.training: Epoch 1: train_loss=..., train_acc=..., val_loss=..., val_acc=..., elapsed_s=...
INFO digitapp.training: Epoch 2: train_loss=..., train_acc=..., val_loss=..., val_acc=..., elapsed_s=...
INFO digitapp.training: Kết thúc huấn luyện (..., stopped_early=False).
INFO digitapp.controllers.model_controller: UC4 save_model đã lưu mô hình tới '...'.
```

### B. Trace chạy thực tế cho Sơ đồ (4) (`RecognitionPresenter.on_predict_drawing`)

```text
DEBUG digitapp.gui.presenter: RecognitionPresenter: nhận sự kiện dự đoán nét vẽ.
DEBUG digitapp.controllers.recognition_controller: RecognitionController(UC7): tiền xử lý nét vẽ (center_by_mass=True, auto_invert=False).
DEBUG digitapp.data.preprocessor: DigitPreprocessor(R10): bbox=(...), resized=(...), center_by_mass=True, shift=(...).
DEBUG digitapp.predictor: Predictor(R11): digit=..., confidence=..., threshold=0.60, is_confident=...
DEBUG digitapp.controllers.recognition_controller: RecognitionController(UC7): digit=..., confidence=..., is_confident=...
```

Khi canvas trống (Rule R12):

```text
DEBUG digitapp.gui.presenter: RecognitionPresenter: nhận sự kiện dự đoán nét vẽ.
DEBUG digitapp.controllers.recognition_controller: RecognitionController(UC7): tiền xử lý nét vẽ (center_by_mass=True, auto_invert=False).
DEBUG digitapp.controllers.recognition_controller: RecognitionController(R12): canvas trống, bỏ qua suy luận.
```
