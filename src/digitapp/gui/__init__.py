"""Package giao diện đồ họa Tkinter cho ứng dụng nhận diện chữ số viết tay."""

from digitapp.gui.app import DigitRecognizerApp, main
from digitapp.gui.canvas_view import DrawingCanvasView
from digitapp.gui.presenter import IRecognitionView, RecognitionPresenter

__all__ = [
    "DigitRecognizerApp",
    "DrawingCanvasView",
    "IRecognitionView",
    "RecognitionPresenter",
    "main",
]
