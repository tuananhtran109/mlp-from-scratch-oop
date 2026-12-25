# Sơ đồ tuần tự phân hệ A (Khớp trace chạy thực tế mức `DEBUG`)

Hai sơ đồ dưới đây được đối chiếu trực tiếp với thứ tự gọi hàm (`sys.setprofile`) và nhật ký `logging` mức `DEBUG` khi chạy trên mã nguồn thật.

---

## Sơ đồ tuần tự (1): `forward` / `backward` qua `Sequential` (UC2 + Backprop)

Mô tả luồng suy luận qua `ModelController.forward` (tạm chuyển `eval()` để `Dropout` tắt tất định rồi khôi phục `train()`) và lan truyền ngược qua `CrossEntropyLoss` → `Sequential` (`Dense -> ReLU -> Dropout -> Dense -> Softmax`).

```mermaid
sequenceDiagram
    autonumber
    actor Caller as Người gọi / Trainer
    participant MC as ModelController
    participant Seq as Sequential
    participant D1 as Dense1
    participant R1 as ReLU
    participant Drop as Dropout
    participant D2 as Dense2
    participant SM as Softmax
    participant CE as CrossEntropyLoss

    Note over Caller,CE: Pha 1 — Lan truyền thuận (Forward) qua ModelController (UC2)
    Caller->>MC: forward(seq, x, eval_mode=True)
    MC->>Seq: training (lưu trạng thái gốc)
    MC->>MC: _to_tensor(x, "x")
    MC->>Seq: eval()
    activate Seq
    Seq->>D1: eval()
    Seq->>R1: eval()
    Seq->>Drop: eval()
    Seq->>D2: eval()
    Seq->>SM: eval()
    deactivate Seq

    MC->>Seq: forward(x_tensor)
    activate Seq
    Seq->>D1: forward(x_tensor)
    D1-->>Seq: h1
    Seq->>R1: forward(h1)
    R1-->>Seq: a1
    Seq->>Drop: forward(a1)
    Drop-->>Seq: d1 (eval giữ nguyên)
    Seq->>D2: forward(d1)
    D2-->>Seq: logits
    Seq->>SM: forward(logits)
    SM-->>Seq: probs
    Seq-->>MC: probs
    deactivate Seq

    MC->>Seq: train() (khôi phục trạng thái gốc trong finally)
    activate Seq
    Seq->>D1: train()
    Seq->>R1: train()
    Seq->>Drop: train()
    Seq->>D2: train()
    Seq->>SM: train()
    deactivate Seq

    Note right of MC: DEBUG digitapp.controllers.model_controller:<br/>UC2 forward hoàn tất với đầu ra shape (2, 2).
    MC-->>Caller: probs

    Note over Caller,CE: Pha 2 — Tính Loss và Lan truyền ngược (Backward)
    Caller->>CE: forward(probs, y)
    CE->>CE: _validate_inputs(probs, y, require_2d=True)
    CE-->>Caller: loss_value (float)

    Caller->>CE: backward()
    CE->>CE: _require_cache(_cache)
    CE-->>Caller: grad_loss (đã chia N)

    Caller->>Seq: backward(grad_loss)
    activate Seq
    Seq->>SM: backward(grad_loss)
    SM-->>Seq: g_logits
    Seq->>D2: backward(g_logits)
    Note right of D2: Cộng dồn _weights.grad, _bias.grad
    D2-->>Seq: g_d1
    Seq->>Drop: backward(g_d1)
    Drop-->>Seq: g_a1
    Seq->>R1: backward(g_a1)
    R1-->>Seq: g_h1
    Seq->>D1: backward(g_h1)
    Note right of D1: Cộng dồn _weights.grad, _bias.grad
    D1-->>Seq: grad_x
    Seq-->>Caller: grad_x
    deactivate Seq
```

---

## Sơ đồ tuần tự (2): Dựng mô hình từ JSON (`ModelBuilder` + `LayerFactory`) và nạp trọng số (`NpzModelRepository`)

### 2A. Dựng mô hình từ `config/config.json` (UC1, Rule R5)

```mermaid
sequenceDiagram
    autonumber
    actor Caller as Người gọi / CLI
    participant MC as ModelController
    participant Cfg as AppConfig
    participant MB as ModelBuilder
    participant LF as LayerFactory
    participant Layer as Dense / ReLU / Dropout / Softmax
    participant Seq as Sequential

    Caller->>MC: build_model("config/config.json")
    MC->>Cfg: AppConfig("config/config.json")
    MC->>Cfg: load()
    Cfg->>Cfg: validate()
    MC->>Cfg: model_layers
    Cfg-->>MC: layers_cfg (7 dict)

    MC->>MB: from_config(layers_cfg)
    activate MB
    MB->>MB: __init__()

    loop Với mỗi layer_cfg trong layers_cfg
        MB->>MB: add(layer_cfg)
        MB->>MB: _create_layer(layer_type, params)
        MB->>LF: get_layer_class(layer_type)
        MB->>LF: create(layer_type, **params)
        LF->>LF: _prepare_kwargs() & _resolve_initializer()
        LF->>Layer: __init__(**resolved_kwargs)
        Layer-->>LF: layer_instance
        LF-->>MB: layer_instance
        MB->>MB: _validate_and_advance_dim() [Rule R5]
    end

    MB->>MB: build() [kiểm tra lại chuỗi kích thước R5]
    MB->>Seq: Sequential(layers)
    activate Seq
    loop Với mỗi layer
        Seq->>Seq: add(layer) & _contains_layer()
    end
    Seq-->>MB: model
    deactivate Seq
    MB-->>MC: model
    deactivate MB

    Note right of MC: INFO digitapp.controllers.model_controller:<br/>UC1 build_model thành công: 7 lớp, 6 tham số.
    MC-->>Caller: model (Sequential)
```

### 2B. Nạp lại cấu trúc và trọng số từ `.json` + `.npz` (UC4, Rule R6)

```mermaid
sequenceDiagram
    autonumber
    actor Caller as Người gọi / EvaluateController
    participant MC as ModelController
    participant Repo as NpzModelRepository
    participant LF as LayerFactory
    participant MB as ModelBuilder
    participant Seq as Sequential

    Caller->>MC: load_model("demo_mlp")
    MC->>MC: _validate_path("demo_mlp")
    MC->>Repo: load("demo_mlp")
    activate Repo
    Repo->>Repo: _resolve_paths("demo_mlp") -> (.json, .npz)
    Note right of Repo: Đọc .json và kiểm tra format_version == 1 [Rule R6]

    Repo->>Repo: _deserialize_layer(arch)
    loop Với mỗi lớp con trong arch["layers"]
        Repo->>Repo: _deserialize_layer(child)
        Repo->>LF: from_config(child)
        LF->>LF: create(type, **params)
        LF-->>Repo: child_layer
    end

    Repo->>MB: ModelBuilder() -> add(child)... -> build()
    MB->>Seq: Sequential(children)
    Seq-->>Repo: model

    Repo->>Seq: state_dict() -> expected_state
    Repo->>Repo: _validate_param_metadata(params_meta, expected_state)
    Note right of Repo: Mở .npz (allow_pickle=False)<br/>Kiểm tra tập khóa, shape (ShapeMismatchError), dtype

    Repo->>Seq: load_state_dict(loaded_state) [Rule R6]
    activate Seq
    loop Với mỗi lớp con có tham số
        Seq->>Seq: trích prefix "{idx}." -> layer.load_state_dict(sub_state)
    end
    Seq-->>Repo: hoàn tất nạp nguyên tử
    deactivate Seq

    Repo-->>MC: model
    deactivate Repo
    Note right of MC: INFO digitapp.controllers.model_controller:<br/>UC4 load_model đã nạp mô hình từ 'demo_mlp'.
    MC-->>Caller: model
```

---

## Nhật ký đối chiếu mức `DEBUG` (Kết quả chạy thực tế)

```text
INFO digitapp.controllers.model_controller: UC1 build_model thành công: 7 lớp, 6 tham số.
DEBUG digitapp.controllers.model_controller: UC2 forward hoàn tất với đầu ra shape (2, 2).
INFO digitapp.controllers.model_controller: UC4 save_model đã lưu mô hình tới 'demo_mlp'.
INFO digitapp.controllers.model_controller: UC4 load_model đã nạp mô hình từ 'demo_mlp'.
```
