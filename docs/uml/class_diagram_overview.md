# Sơ đồ lớp UML tổng thể (Đồng bộ mã nguồn `src/`)

Sơ đồ tổng thể dưới đây thể hiện **46 lớp/interface trọng tâm** (100% đều là lớp Python thực tế trong `src/`, vượt mức `>= 16 lớp`) xuyên suốt 4 tầng kiến trúc và cả hai phân hệ (**A: lõi `nnlib` + `ModelController`** và **B: `optim`, `training`, `digitapp`**), thể hiện đầy đủ **5 loại quan hệ UML**.

```mermaid
classDiagram
    direction TB

    namespace Tang_1_Giao_Dien {
        class CliApp {
            -_train_controller: TrainController
            -_evaluate_controller: EvaluateController
            -_recognition_controller: RecognitionController
            -_parser: ArgumentParser
            +run(argv) int
        }
        class IRecognitionView {
            <<interface>>
            +get_canvas_image()* Image
            +clear_canvas()* None
            +show_result(result)* None
            +show_warning(message)* None
            +show_error(message)* None
            +set_status(message)* None
        }
        class DrawingCanvasView {
            -_canvas_size: int
            -_brush_width: int
            -_image: Image
            +draw_stroke(x0, y0, x1, y1) None
            +get_canvas_image() Image
            +show_result(result) None
        }
        class RecognitionPresenter {
            -_view: IRecognitionView
            -_controller: RecognitionController
            -_last_result: RecognitionResult
            +initialize(config, model_path) bool
            +on_predict_drawing() None
            +on_predict_file(image_path) None
            +on_clear() None
        }
        class DigitRecognizerApp {
            -_controller: RecognitionController
            -_view: DrawingCanvasView
            -_presenter: RecognitionPresenter
            +build() tuple
            +run(auto_close_ms) int
        }
    }

    namespace Tang_2_Ung_Dung_Controllers {
        class ModelController {
            -_repository: IModelRepository
            -_grad_checker: GradientChecker
            -_loss_fn: ILossFunction
            +build_model(config, input_dim, name) Sequential
            +forward(model, x, eval_mode) Tensor
            +check_gradients(model, x, y, loss_fn, check_inputs) dict
            +save_model(model, path) None
            +load_model(path) Layer
        }
        class TrainController {
            -_repository: IModelRepository
            -_model_controller: ModelController
            +train(config, overrides, extra_callbacks) dict
        }
        class EvaluateController {
            -_repository: IModelRepository
            +evaluate(model_path, data_dir, config) dict
        }
        class RecognitionController {
            -_predictor: Predictor
            -_preprocessor: ITransform
            -_repository: IModelRepository
            -_confidence_threshold: float
            +load_app_settings(config) dict
            +load_model(model_path, config) Predictor
            +recognize_drawing(image) RecognitionResult
            +recognize_file(image_path) RecognitionResult
        }
    }

    namespace Tang_3_Loi_Phan_He_A {
        class NNError {
            #_message: str
            +message() str
        }
        class Tensor {
            #_data: ndarray
            +shape() tuple~int~
            +dtype() dtype
            +check_shape(expected) None
            +copy() Tensor
        }
        class Parameter {
            -_name: str
            -_grad: ndarray
            +zero_grad() None
        }
        class Layer {
            <<abstract>>
            #_name: str
            #_training: bool
            +forward(x)* Tensor
            +backward(grad_out)* Tensor
            +parameters() list~Parameter~
            +train() None
            +eval() None
            +state_dict() dict~str, ndarray~
            +load_state_dict(state) None
        }
        class Dense {
            -_in_features: int
            -_out_features: int
            -_weights: Parameter
            -_bias: Parameter
            -_cache_x: Tensor
            +forward(x) Tensor
            +backward(grad_out) Tensor
        }
        class Activation {
            <<abstract>>
            #_cache: ndarray
        }
        class ReLU {
            -_input_dtype: dtype
            +forward(x) Tensor
            +backward(grad_out) Tensor
        }
        class Softmax {
            -_axis: int
            +forward(x) Tensor
            +backward(grad_out) Tensor
        }
        class Dropout {
            -_rate: float
            -_seed: int
            -_mask: ndarray
            -_rng: Generator
            +forward(x) Tensor
            +backward(grad_out) Tensor
        }
        class Sequential {
            -_layers: list~Layer~
            -_has_forwarded: bool
            +add(layer) Sequential
            +forward(x) Tensor
            +backward(grad_out) Tensor
            +parameters() list~Parameter~
        }
        class IInitializer {
            <<interface>>
            #_seed: int
            #_rng: Generator
            +initialize(shape, dtype)* ndarray
        }
        class LayerFactory {
            -_registry: dict~str, type~
            +register(name)$ Callable
            +create(layer_type)$ Layer
            +from_config(config)$ Layer
        }
        class ModelBuilder {
            -_input_dim: int
            -_current_dim: int
            -_layers: list~Layer~
            +add(layer_or_type) ModelBuilder
            +build() Sequential
            +from_config(config)$ Sequential
        }
        class ILossFunction {
            <<interface>>
            +forward(y_pred, y_true)* float
            +backward()* Tensor
        }
        class CrossEntropyLoss {
            -_eps: float
            -_cache: tuple
            +forward(y_pred, y_true) float
            +backward() Tensor
        }
        class MSELoss {
            -_cache: tuple
            +forward(y_pred, y_true) float
            +backward() Tensor
        }
        class GradientChecker {
            -_epsilon: float
            -_tolerance: float
            +check_loss(loss_fn, y_pred, y_true) float
            +check_input(layer, loss_fn, x, y_true) float
            +check_parameters(model, loss_fn, x, y_true) dict
        }
        class IModelRepository {
            <<interface>>
            +save(model, path)* None
            +load(path)* Layer
        }
    }

    namespace Tang_3_Loi_Phan_He_B {
        class AppError
        class IOptimizer {
            <<interface>>
            #_lr: float
            +step(params)* None
            +zero_grad(params) None
        }
        class SGD {
            -_momentum: float
            -_velocities: dict~int, ndarray~
            +step(params) None
        }
        class Adam {
            -_beta1: float
            -_beta2: float
            -_eps: float
            -_m: dict~int, ndarray~
            -_v: dict~int, ndarray~
            -_t: int
            +step(params) None
        }
        class OptimizerFactory {
            -_registry: dict~str, type~
            +create(optimizer_name)$ IOptimizer
            +from_config(config)$ IOptimizer
        }
        class Trainer {
            -_model: Layer
            -_loss: ILossFunction
            -_optimizer: IOptimizer
            -_callbacks: list~ICallback~
            -_history: TrainingHistory
            -_stop_requested: bool
            +fit(train_loader, epochs, val_loader) TrainingHistory
            +evaluate(data_loader) dict
            +request_stop() None
        }
        class ICallback {
            <<interface>>
            #_trainer: Trainer
            +set_trainer(trainer) None
            +on_train_begin(logs) None
            +on_epoch_end(epoch, logs) None
            +on_train_end(logs) None
        }
        class EarlyStopping {
            -_patience: int
            -_min_delta: float
            -_monitor: str
            -_best: float
            -_wait: int
            +on_epoch_end(epoch, logs) None
        }
        class CheckpointCallback {
            -_repository: IModelRepository
            -_save_path: str
            +on_epoch_end(epoch, logs) None
        }
        class TrainingHistory {
            -_records: list~dict~
            +record(metrics) None
            +get_metric(name) list~float~
        }
        class IDataset {
            <<interface>>
        }
        class MnistDataset {
            -_images: ndarray
            -_labels: ndarray
            +from_idx(images_path, labels_path)$ MnistDataset
            +split(val_ratio, seed) tuple
        }
        class DataLoader {
            -_dataset: IDataset
            -_batch_size: int
            -_shuffle: bool
            -_encoder: OneHotEncoder
            -_rng: Generator
        }
        class ConfusionMatrix {
            -_num_classes: int
            -_matrix: ndarray
            +update(y_true, y_pred) None
            +accuracy() float
        }
        class ITransform {
            <<interface>>
            +__call__(x)* ndarray
        }
        class DigitPreprocessor {
            -_target_size: int
            -_box_size: int
            -_empty_threshold: float
            +process_to_2d(image) ndarray
            +process(image) ndarray
            +__call__(x) ndarray
        }
        class Predictor {
            -_model: Layer
            -_threshold: float
            +from_repository(repository, model_path, threshold)$ Predictor
            +predict(vector) Prediction
        }
    }

    namespace Tang_4_Ha_Tang {
        class NpzModelRepository {
            -_base_path: Path
            +FORMAT_VERSION: int
            +save(model, path) None
            +load(path) Layer
        }
        class AppConfig {
            -_path: Path
            -_values: dict
            +load() None
            +validate() None
        }
    }

    %% 1. Ke thua (Inheritance)
    Tensor <|-- Parameter
    Layer <|-- Dense
    Layer <|-- Activation
    Layer <|-- Dropout
    Layer <|-- Sequential
    Activation <|-- ReLU
    Activation <|-- Softmax
    NNError <|-- AppError

    %% 2. Thuc thi interface (Realization)
    ILossFunction <|.. CrossEntropyLoss
    ILossFunction <|.. MSELoss
    IOptimizer <|.. SGD
    IOptimizer <|.. Adam
    IModelRepository <|.. NpzModelRepository
    ICallback <|.. EarlyStopping
    ICallback <|.. CheckpointCallback
    IDataset <|.. MnistDataset
    ITransform <|.. DigitPreprocessor
    IRecognitionView <|.. DrawingCanvasView

    %% 3. Hop thanh (Composition)
    Dense *-- Parameter : _weights, _bias
    Trainer *-- TrainingHistory : _history
    DigitRecognizerApp *-- DrawingCanvasView : _view
    DigitRecognizerApp *-- RecognitionPresenter : _presenter

    %% 4. Ket tap (Aggregation) - gom cac mui ten xuyen phan he A <-> B
    Sequential o-- Layer : _layers
    Trainer o-- Layer : _model (B->A)
    Trainer o-- ILossFunction : _loss (B->A)
    Trainer o-- IOptimizer : _optimizer
    Trainer o-- ICallback : _callbacks
    ICallback --> Trainer : _trainer
    CheckpointCallback o-- IModelRepository : _repository (B->A)
    DataLoader o-- IDataset : _dataset
    ModelController o-- IModelRepository : _repository
    ModelController o-- GradientChecker : _grad_checker
    ModelController o-- ILossFunction : _loss_fn
    TrainController o-- ModelController : _model_controller (B->A)
    TrainController o-- IModelRepository : _repository (B->A)
    EvaluateController o-- IModelRepository : _repository (B->A)
    RecognitionController o-- Predictor : _predictor
    RecognitionController o-- ITransform : _preprocessor
    RecognitionController o-- IModelRepository : _repository (B->A)
    Predictor o-- Layer : _model (B->A)
    RecognitionPresenter o-- IRecognitionView : _view
    RecognitionPresenter o-- RecognitionController : _controller
    DigitRecognizerApp o-- RecognitionController : _controller
    CliApp o-- TrainController : _train_controller
    CliApp o-- EvaluateController : _evaluate_controller
    CliApp o-- RecognitionController : _recognition_controller

    %% 5. Phu thuoc (Dependency) - gom cac mui ten xuyen phan he A <-> B
    IOptimizer ..> Parameter : step(params) (B->A)
    Dense ..> IInitializer : weight/bias init
    LayerFactory ..> Layer : create()
    OptimizerFactory ..> IOptimizer : create()
    ModelBuilder ..> LayerFactory : create layer
    ModelBuilder ..> Sequential : build()
    NpzModelRepository ..> LayerFactory : from_config()
    NpzModelRepository ..> ModelBuilder : rebuild Sequential
    GradientChecker ..> Layer : check_input/params
    GradientChecker ..> ILossFunction : check_loss
    TrainController ..> Trainer : fit()
    TrainController ..> OptimizerFactory : from_config()
    TrainController ..> AppConfig : load
    RecognitionController ..> AppConfig : load_app_settings()
    Predictor ..> IModelRepository : from_repository() (B->A)
```

## Bảng đối chiếu 5 loại quan hệ UML (Mục 6 checklist)

| Loại quan hệ | Ký hiệu | Ví dụ trong mã nguồn (chú ý quan hệ xuyên phân hệ A ↔ B) |
| --- | --- | --- |
| **Kế thừa** (Inheritance) | `──▷` (`<\|--`) | `Parameter` → `Tensor`; `Dense`, `Activation`, `Dropout`, `Sequential`, `Flatten` → `Layer`; `ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `LeakyReLU` → `Activation`; **`AppError`, `DataFormatError`, `EmptyCanvasError` (B) → `NNError` (A)** |
| **Thực thi interface** (Realization) | `┄┄▷` (`<\|..`) | `MSELoss`, `CrossEntropyLoss` → `ILossFunction`; `SGD`, `Adam`, `RMSprop` → `IOptimizer`; `HeInitializer`, `XavierInitializer`, `ZerosInitializer` → `IInitializer`; `NpzModelRepository` → `IModelRepository`; `MnistDataset` → `IDataset`; `DigitPreprocessor` → `ITransform`; `DrawingCanvasView` → `IRecognitionView`; `LoggingCallback`, `EarlyStopping`, `CheckpointCallback`, `CsvLoggerCallback` → `ICallback` |
| **Hợp thành** (Composition) | `◆──` (`*--`) | `Dense ◆── Parameter` (`_weights`, `_bias`); `Trainer ◆── TrainingHistory` (`_history`); `DataLoader ◆── OneHotEncoder` (`_encoder`); `DigitRecognizerApp ◆── DrawingCanvasView, RecognitionPresenter` |
| **Kết tập** (Aggregation) | `◇──` (`o--`) | `Sequential ◇── Layer`; **`Trainer`, `Predictor` (B) `◇── Layer / Sequential`, `ILossFunction` (A)**; `Trainer ◇── IOptimizer, ICallback`; **`CheckpointCallback`, `RecognitionController` (B) `◇── IModelRepository` (A)**; `ModelController ◇── IModelRepository, GradientChecker, ILossFunction`; **`TrainController`, `EvaluateController` (B) `◇── ModelController / IModelRepository` (A)**; `CliApp ◇── TrainController, EvaluateController, RecognitionController` |
| **Phụ thuộc** (Dependency) | `┄┄>` (`..>`) | **`IOptimizer.step` (B) `..> Parameter` (A)**; **`Predictor.from_repository` (B) `..> IModelRepository` (A)**; `LayerFactory ..> Layer`; `ModelBuilder ..> LayerFactory, Sequential`; `NpzModelRepository ..> LayerFactory, ModelBuilder`; `GradientChecker ..> Layer, ILossFunction`; `RecognitionController ..> AppConfig` |
