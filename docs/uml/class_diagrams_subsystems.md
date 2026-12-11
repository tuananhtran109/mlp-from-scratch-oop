# Sơ đồ lớp UML chi tiết theo từng phân hệ và module

Tài liệu này mô tả đầy đủ từng lớp, thuộc tính private (`_ten`) và phương thức công khai đồng bộ 100% với mã nguồn trong `src/`.

## 1. Module `nnlib.tensor`, `nnlib.exceptions` và `digitapp.exceptions`

```mermaid
classDiagram
    class Exception {
        <<built-in>>
    }
    class NNError {
        -_message: str
        +message() str
    }
    class ShapeMismatchError
    class InvalidConfigError
    class StateError
    class ModelFileError
    class AppError
    class DataFormatError
    class EmptyCanvasError

    Exception <|-- NNError
    NNError <|-- ShapeMismatchError
    NNError <|-- InvalidConfigError
    NNError <|-- StateError
    NNError <|-- ModelFileError
    NNError <|-- AppError
    AppError <|-- DataFormatError
    AppError <|-- EmptyCanvasError

    class Tensor {
        #_data: ndarray
        +data() ndarray
        +shape() tuple~int~
        +dtype() dtype
        +ndim() int
        +T() Tensor
        +check_shape(expected) None
        +copy() Tensor
        -_extract_operand(other) ndarray
    }
    class Parameter {
        -_name: str
        -_grad: ndarray
        +name() str
        +grad() ndarray
        +zero_grad() None
    }
    Tensor <|-- Parameter
    Tensor ..> InvalidConfigError : raises
    Tensor ..> ShapeMismatchError : raises
```

## 2. Module `nnlib.layers` và `nnlib.initializers` (Composite, Factory và 2 bài mở rộng)

```mermaid
classDiagram
    class IInitializer {
        <<interface>>
        #_seed: int
        #_rng: Generator
        +seed() int
        #_validate_shape(shape, min_ndim)$ None
        +initialize(shape, dtype)* ndarray
    }
    class HeInitializer {
        +initialize(shape, dtype) ndarray
    }
    class XavierInitializer {
        +initialize(shape, dtype) ndarray
    }
    class ZerosInitializer {
        +initialize(shape, dtype) ndarray
    }
    IInitializer <|.. HeInitializer
    IInitializer <|.. XavierInitializer
    IInitializer <|.. ZerosInitializer

    class Layer {
        <<abstract>>
        #_name: str
        #_training: bool
        +name() str
        +training() bool
        +forward(x)* Tensor
        +backward(grad_out)* Tensor
        +parameters() list~Parameter~
        +train() None
        +eval() None
        #_require_cache(cache) T
        +state_dict() dict~str, ndarray~
        +load_state_dict(state) None
    }
    class Dense {
        -_in_features: int
        -_out_features: int
        -_weights: Parameter
        -_bias: Parameter
        -_cache_x: Tensor
        +in_features() int
        +out_features() int
        +weights() Parameter
        +bias() Parameter
        +parameters() list~Parameter~
        +forward(x) Tensor
        +backward(grad_out) Tensor
    }
    class Activation {
        <<abstract>>
        #_cache: ndarray
        #_prepare_grad(grad_out, ref, dtype)$ ndarray
    }
    class ReLU {
        -_input_dtype: dtype
        +forward(x) Tensor
        +backward(grad_out) Tensor
    }
    class Sigmoid {
        +forward(x) Tensor
        +backward(grad_out) Tensor
    }
    class Tanh {
        +forward(x) Tensor
        +backward(grad_out) Tensor
    }
    class Softmax {
        -_axis: int
        +axis() int
        +forward(x) Tensor
        +backward(grad_out) Tensor
    }
    class LeakyReLU {
        <<extension>>
        -_alpha: float
        -_input_dtype: dtype
        +alpha() float
        +forward(x) Tensor
        +backward(grad_out) Tensor
    }
    class Dropout {
        -_rate: float
        -_seed: int
        -_rng: Generator
        -_mask: ndarray
        -_cache_meta: tuple
        +rate() float
        +seed() int
        +forward(x) Tensor
        +backward(grad_out) Tensor
    }
    class Flatten {
        <<extension>>
        -_input_shape: tuple~int~
        -_input_dtype: dtype
        +forward(x) Tensor
        +backward(grad_out) Tensor
    }
    class Sequential {
        -_layers: list~Layer~
        -_has_forwarded: bool
        +layers() list~Layer~
        +add(layer) Sequential
        +forward(x) Tensor
        +backward(grad_out) Tensor
        +parameters() list~Parameter~
        +train() None
        +eval() None
        +state_dict() dict~str, ndarray~
        +load_state_dict(state) None
    }
    class LayerFactory {
        -_registry: dict~str, type~
        -_initializer_registry: dict~str, type~
        +register(name)$ Callable
        +get_layer_class(layer_type)$ type~Layer~
        +available_types()$ list~str~
        +get_type_name(layer_cls)$ str
        +create(layer_type)$ Layer
        +from_config(config)$ Layer
    }

    Layer <|-- Dense
    Layer <|-- Activation
    Layer <|-- Dropout
    Layer <|-- Flatten
    Layer <|-- Sequential
    Activation <|-- ReLU
    Activation <|-- Sigmoid
    Activation <|-- Tanh
    Activation <|-- Softmax
    Activation <|-- LeakyReLU

    Sequential o-- Layer : _layers
    Dense ..> IInitializer : weight_initializer, bias_initializer
    LayerFactory ..> Layer : creates
    LayerFactory ..> IInitializer : _resolve_initializer()
```

## 3. Module `nnlib.losses`, `nnlib.gradcheck`, `nnlib.models` và `nnlib.io`

```mermaid
classDiagram
    class ILossFunction {
        <<interface>>
        +forward(y_pred, y_true)* float
        +backward()* Tensor
        #_require_cache(cache) T
        #_validate_inputs(y_pred, y_true, require_2d)$ None
    }
    class MSELoss {
        -_cache: tuple
        +forward(y_pred, y_true) float
        +backward() Tensor
    }
    class CrossEntropyLoss {
        -_eps: float
        -_cache: tuple
        +eps() float
        +forward(y_pred, y_true) float
        +backward() Tensor
    }
    ILossFunction <|.. MSELoss
    ILossFunction <|.. CrossEntropyLoss

    class GradientChecker {
        -_epsilon: float
        -_tolerance: float
        +epsilon() float
        +tolerance() float
        +relative_error(analytical, numerical)$ float
        +is_valid(errors) bool
        +check_loss(loss_fn, y_pred, y_true) float
        +check_input(layer, loss_fn, x, y_true) float
        +check_parameters(model, loss_fn, x, y_true) dict
    }
    GradientChecker ..> ILossFunction
    GradientChecker ..> Layer

    class ModelBuilder {
        -_input_dim: int
        -_current_dim: int
        -_name: str
        -_layers: list~Layer~
        +input_dim() int
        +current_dim() int
        +layers() list~Layer~
        +add(layer_or_type) ModelBuilder
        +build() Sequential
        +from_config(config, input_dim, name)$ Sequential
    }
    class IModelRepository {
        <<interface>>
        +save(model, path)* None
        +load(path)* Layer
    }
    class NpzModelRepository {
        +FORMAT_VERSION: int
        -_base_path: Path
        +base_path() Path
        +save(model, path) None
        +load(path) Layer
        -_serialize_layer(layer)$ dict
        -_deserialize_layer(spec)$ Layer
    }

    IModelRepository <|.. NpzModelRepository
    ModelBuilder ..> LayerFactory
    ModelBuilder ..> Sequential
    NpzModelRepository ..> LayerFactory
    NpzModelRepository ..> ModelBuilder
```

## 4. Module `nnlib.optim` và `nnlib.training` (Strategy và Observer — Phân hệ B)

```mermaid
classDiagram
    class IOptimizer {
        <<interface>>
        #_lr: float
        +lr() float
        +step(params)* None
        +zero_grad(params) None
    }
    class SGD {
        -_momentum: float
        -_velocities: dict~int, ndarray~
        +momentum() float
        +step(params) None
    }
    class Adam {
        -_beta1: float
        -_beta2: float
        -_eps: float
        -_m: dict~int, ndarray~
        -_v: dict~int, ndarray~
        -_t: int
        +beta1() float
        +beta2() float
        +eps() float
        +t() int
        +step(params) None
    }
    class RMSprop {
        <<extension>>
        -_rho: float
        -_eps: float
        -_sq_avg: dict~int, ndarray~
        +rho() float
        +eps() float
        +sq_avg() dict~int, ndarray~
        +step(params) None
    }
    class OptimizerFactory {
        -_registry: dict~str, type~
        +register(name)$ Callable
        +create(optimizer_name)$ IOptimizer
        +from_config(config)$ IOptimizer
    }
    IOptimizer <|.. SGD
    IOptimizer <|.. Adam
    IOptimizer <|.. RMSprop
    OptimizerFactory ..> IOptimizer

    class TrainingHistory {
        -_records: list~dict~
        +records() list~dict~
        +record(metrics) None
        +get_metric(name) list~float~
        +to_dict() dict
        +latest() dict
        +clear() None
    }
    class ICallback {
        <<interface>>
        #_trainer: Trainer
        +trainer() Trainer
        +set_trainer(trainer) None
        +on_train_begin(logs) None
        +on_epoch_end(epoch, logs) None
        +on_train_end(logs) None
    }
    class LoggingCallback {
        -_logger: Logger
        -_level: int
        +on_train_begin(logs) None
        +on_epoch_end(epoch, logs) None
        +on_train_end(logs) None
    }
    class EarlyStopping {
        -_patience: int
        -_min_delta: float
        -_monitor: str
        -_restore_best_weights: bool
        -_best: float
        -_best_epoch: int
        -_wait: int
        -_best_weights: dict
        -_restored: bool
        +on_train_begin(logs) None
        +on_epoch_end(epoch, logs) None
        +on_train_end(logs) None
    }
    class CheckpointCallback {
        -_repository: IModelRepository
        -_save_path: str
        -_monitor: str
        -_save_best_only: bool
        -_best: float
        +on_train_begin(logs) None
        +on_epoch_end(epoch, logs) None
    }
    class CsvLoggerCallback {
        <<extension>>
        -_filepath: Path
        -_append: bool
        -_fieldnames: list~str~
        -_rows_written: int
        -_logger: Logger
        +filepath() Path
        +append() bool
        +fieldnames() list~str~
        +rows_written() int
        +on_train_begin(logs) None
        +on_epoch_end(epoch, logs) None
        +on_train_end(logs) None
    }
    class Trainer {
        -_model: Layer
        -_loss: ILossFunction
        -_optimizer: IOptimizer
        -_callbacks: list~ICallback~
        -_history: TrainingHistory
        -_stop_requested: bool
        +add_callback(callback) None
        +request_stop() None
        +evaluate(data_loader) dict
        +fit(train_loader, epochs, val_loader) TrainingHistory
    }

    ICallback <|.. LoggingCallback
    ICallback <|.. EarlyStopping
    ICallback <|.. CheckpointCallback
    ICallback <|.. CsvLoggerCallback
    Trainer *-- TrainingHistory
    Trainer o-- ICallback
    Trainer o-- IOptimizer
    ICallback --> Trainer : _trainer
```

## 5. Module `digitapp`: Dữ liệu, Predictor, Metrics, Config và Controllers

```mermaid
classDiagram
    class IDataset {
        <<interface>>
    }
    class MnistDataset {
        -_images: ndarray
        -_labels: ndarray
        +images() ndarray
        +labels() ndarray
        +from_idx(images_path, labels_path)$ MnistDataset
        +split(val_ratio, seed) tuple
    }
    class ITransform {
        <<interface>>
        +__call__(x)* ndarray
    }
    class OneHotEncoder {
        -_num_classes: int
        +num_classes() int
        +__call__(labels) ndarray
    }
    class Normalizer {
        -_scale: float
        +scale() float
        +__call__(x) ndarray
    }
    class DigitPreprocessor {
        -_target_size: int
        -_box_size: int
        -_empty_threshold: float
        +target_size() int
        +box_size() int
        +empty_threshold() float
        +process_to_2d(image) ndarray
        +process(image) ndarray
        +__call__(x) ndarray
    }
    class DataLoader {
        -_dataset: IDataset
        -_batch_size: int
        -_shuffle: bool
        -_one_hot: bool
        -_encoder: OneHotEncoder
        -_rng: Generator
    }
    class ConfusionMatrix {
        -_num_classes: int
        -_matrix: ndarray
        +update(y_true, y_pred) None
        +reset() None
        +accuracy() float
        +per_class_recall() ndarray
        +format_table() str
        +from_predictions(y_true, y_pred, num_classes)$ ConfusionMatrix
    }
    class AppConfig {
        -_path: Path
        -_values: dict
        +load() None
        +validate() None
        +from_dict(values)$ AppConfig
        +model_path() str
        +confidence_threshold() float
        +canvas_size() int
        +brush_width() int
        +log_dir() str
    }
    class Prediction {
        <<dataclass>>
        +digit: int
        +probabilities: tuple~float~
        +confidence: float
        +is_confident: bool
        +message: str
    }
    class Predictor {
        -_model: Layer
        -_threshold: float
        +model() Layer
        +threshold() float
        +from_repository(repository, model_path, threshold)$ Predictor
        +predict(vector) Prediction
    }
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
    class RecognitionResult {
        <<dataclass>>
        +digit: int
        +probabilities: tuple~float~
        +confidence: float
        +is_confident: bool
        +is_empty: bool
        +message: str
        +prediction: Prediction
        +processed_image: ndarray
    }
    class RecognitionController {
        +EMPTY_CANVAS_MESSAGE: str$
        -_predictor: Predictor
        -_preprocessor: ITransform
        -_repository: IModelRepository
        -_model_path: str
        -_confidence_threshold: float
        +predictor() Predictor
        +preprocessor() ITransform
        +repository() IModelRepository
        +model_path() str
        +confidence_threshold() float
        +is_model_loaded() bool
        +load_app_settings(config) dict
        +load_model(model_path, config) Predictor
        +recognize_drawing(image) RecognitionResult
        +recognize_file(image_path) RecognitionResult
    }

    IDataset <|.. MnistDataset
    ITransform <|.. OneHotEncoder
    ITransform <|.. Normalizer
    ITransform <|.. DigitPreprocessor
    DataLoader o-- IDataset
    DataLoader *-- OneHotEncoder
    Predictor ..> Prediction : creates
    TrainController o-- ModelController
    TrainController ..> AppConfig
    TrainController ..> DataLoader
    TrainController ..> MnistDataset
    EvaluateController ..> AppConfig
    EvaluateController ..> DataLoader
    EvaluateController ..> MnistDataset
    EvaluateController ..> ConfusionMatrix
    RecognitionController o-- Predictor : _predictor
    RecognitionController o-- ITransform : _preprocessor
    RecognitionController ..> AppConfig
    RecognitionController ..> RecognitionResult : returns
    RecognitionResult o-- Prediction : prediction
    ModelController ..> AppConfig
```

## 6. Module `digitapp.cli` và `digitapp.gui` (Giao diện CLI & GUI MVP)

```mermaid
classDiagram
    class CliApp {
        -_train_controller: TrainController
        -_evaluate_controller: EvaluateController
        -_recognition_controller: RecognitionController
        -_parser: ArgumentParser
        +parser() ArgumentParser
        +train_controller() TrainController
        +evaluate_controller() EvaluateController
        +recognition_controller() RecognitionController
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
        -_root: Misc
        -_canvas_size: int
        -_brush_width: int
        -_show_dialogs: bool
        -_image: Image
        -_draw: ImageDraw
        -_last_point: tuple
        -_on_predict: Callable
        -_on_clear: Callable
        -_on_open_file: Callable
        +canvas_size() int
        +brush_width() int
        +bind_actions(on_predict, on_clear, on_open_file) None
        +draw_stroke(x0, y0, x1, y1) None
        +get_canvas_image() Image
        +clear_canvas() None
        +show_result(result) None
        +show_warning(message) None
        +show_error(message) None
        +set_status(message) None
    }
    class RecognitionPresenter {
        -_view: IRecognitionView
        -_controller: RecognitionController
        -_last_result: RecognitionResult
        -_settings: dict
        +view() IRecognitionView
        +controller() RecognitionController
        +last_result() RecognitionResult
        +settings() dict
        +initialize(config, model_path) bool
        +on_predict_drawing() None
        +on_predict_file(image_path) None
        +on_clear() None
    }
    class DigitRecognizerApp {
        -_controller: RecognitionController
        -_config_path: Path
        -_model_path: Path
        -_show_dialogs: bool
        -_root: Tk
        -_view: DrawingCanvasView
        -_presenter: RecognitionPresenter
        +controller() RecognitionController
        +view() DrawingCanvasView
        +presenter() RecognitionPresenter
        +build(withdraw) tuple
        +run(auto_close_ms, withdraw) int
    }

    IRecognitionView <|.. DrawingCanvasView
    RecognitionPresenter o-- IRecognitionView : _view
    DigitRecognizerApp *-- DrawingCanvasView : _view
    DigitRecognizerApp *-- RecognitionPresenter : _presenter
```
