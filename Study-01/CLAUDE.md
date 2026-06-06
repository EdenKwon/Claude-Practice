# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- **Python**: 3.12 at `C:\Users\ybinn\AppData\Local\Programs\Python\Python312\`
- **Key packages**: tensorflow 2.21, pillow, numpy
- To run with a visible console: `python digit_recognizer.py`
- To run without a console (GUI only): `pythonw digit_recognizer.py`
- Double-click launcher: `digit_recognizer_실행.bat`

When running Python commands, the PATH must include the Python 3.12 directory. In PowerShell:
```powershell
$env:PATH = [System.Environment]::GetEnvironmentVariable("PATH","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("PATH","User")
```

## Project: Handwritten Digit Recognizer

Single-file app (`digit_recognizer.py`) with three logical sections:

### Model (`build_and_train_model` / `load_model`)
- On first run: downloads MNIST, trains a 2-conv-layer CNN for 5 epochs (~2 min on CPU), saves to `digit_model.keras`
- On subsequent runs: loads `digit_model.keras` directly (fast)
- Delete `digit_model.keras` to force retraining

### Image preprocessing (`canvas_to_mnist`)
- Canvas is white background / black stroke; MNIST is inverted (black background / white digit)
- Pipeline: grayscale → Gaussian blur → invert → crop bounding box → square-pad with 25% margin → resize to 28×28
- The 25% padding margin is critical — without it accuracy drops because MNIST digits are never flush to the edge

### GUI (`DigitRecognizerApp`)
- tkinter `Canvas` (400×400) for freehand drawing; simultaneously paints onto a PIL `Image` kept in sync
- `_on_paint` draws both on the tk canvas (for display) and on `self._pil_image` (for prediction)
- `_reset_image` must be called after `canvas.delete("all")` to keep the PIL image in sync
- Catppuccin Mocha color palette (`#1e1e2e` bg, `#cba6f7` accent)
- `pythonw.exe` must be used (not `python.exe`) to suppress the console window on Windows
