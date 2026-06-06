"""
Handwritten Digit Recognizer
- Draws digits on a tkinter canvas
- Trains a simple CNN on MNIST on first run (saved to digit_model.keras)
- Predicts the digit with confidence bar on each "Predict" click
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import tkinter as tk
from tkinter import ttk, font as tkfont

MODEL_PATH = "digit_model.keras"
CANVAS_SIZE = 400
STROKE_WIDTH = 18


# ─── Model ────────────────────────────────────────────────────────────────────

def build_and_train_model():
    """Train a simple CNN on MNIST and save to disk."""
    import tensorflow as tf

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train[..., np.newaxis] / 255.0
    x_test  = x_test[..., np.newaxis] / 255.0

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])

    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    print("Training CNN on MNIST - this takes about 30 seconds ...")
    model.fit(x_train, y_train, epochs=5, batch_size=128,
              validation_data=(x_test, y_test), verbose=1)

    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {acc:.4f}")
    model.save(MODEL_PATH)
    print("Model saved to " + MODEL_PATH)
    return model


def load_model():
    import tensorflow as tf
    if os.path.exists(MODEL_PATH):
        print(f"Loading saved model from {MODEL_PATH} …")
        return tf.keras.models.load_model(MODEL_PATH)
    return build_and_train_model()


# ─── Image preprocessing ──────────────────────────────────────────────────────

def canvas_to_mnist(pil_image: Image.Image) -> np.ndarray:
    """
    Convert the canvas PIL image (white background, black stroke) to a
    28×28 numpy array matching MNIST format (black background, white digit).
    """
    gray = pil_image.convert("L")
    gray = gray.filter(ImageFilter.GaussianBlur(radius=1))

    # Invert: MNIST has white digit on black background
    arr = np.array(gray)
    arr = 255 - arr

    # Crop to bounding box of the digit
    rows = np.any(arr > 30, axis=1)
    cols = np.any(arr > 30, axis=0)
    if not rows.any():
        return np.zeros((1, 28, 28, 1), dtype=np.float32)

    r_min, r_max = np.where(rows)[0][[0, -1]]
    c_min, c_max = np.where(cols)[0][[0, -1]]

    cropped = arr[r_min:r_max+1, c_min:c_max+1]

    # Pad to square and add margin so the digit isn't flush to the edge
    h, w = cropped.shape
    side = max(h, w)
    pad = int(side * 0.25)
    canvas = np.zeros((side + 2*pad, side + 2*pad), dtype=np.uint8)
    y_off = pad + (side - h) // 2
    x_off = pad + (side - w) // 2
    canvas[y_off:y_off+h, x_off:x_off+w] = cropped

    # Resize to 28×28
    img28 = Image.fromarray(canvas).resize((28, 28), Image.LANCZOS)
    arr28 = np.array(img28, dtype=np.float32) / 255.0
    return arr28.reshape(1, 28, 28, 1)


# ─── GUI ──────────────────────────────────────────────────────────────────────

class DigitRecognizerApp:
    def __init__(self, root: tk.Tk, model):
        self.root = root
        self.model = model
        self.root.title("Handwritten Digit Recognizer")
        self.root.resizable(False, False)
        self.root.configure(bg="#1e1e2e")

        self._build_ui()
        self._reset_image()

    # ── UI construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        PAD = 16
        BG = "#1e1e2e"
        SURFACE = "#313244"
        ACCENT = "#cba6f7"
        FG = "#cdd6f4"
        BTN_FG = "#1e1e2e"

        title_font = tkfont.Font(family="Segoe UI", size=16, weight="bold")
        label_font = tkfont.Font(family="Segoe UI", size=11)
        digit_font = tkfont.Font(family="Segoe UI", size=48, weight="bold")
        btn_font   = tkfont.Font(family="Segoe UI", size=11, weight="bold")

        outer = tk.Frame(self.root, bg=BG, padx=PAD, pady=PAD)
        outer.pack()

        # Title
        tk.Label(outer, text="Handwritten Digit Recognizer",
                 font=title_font, bg=BG, fg=ACCENT).pack(pady=(0, PAD))

        # Drawing canvas
        canvas_frame = tk.Frame(outer, bg=SURFACE,
                                highlightbackground=ACCENT, highlightthickness=2)
        canvas_frame.pack()
        self.canvas = tk.Canvas(canvas_frame, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="white", cursor="crosshair",
                                highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<B1-Motion>", self._on_paint)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        tk.Label(outer, text="Draw a digit (0–9) above",
                 font=label_font, bg=BG, fg="#a6adc8").pack(pady=(8, 0))

        # Buttons
        btn_frame = tk.Frame(outer, bg=BG)
        btn_frame.pack(pady=12)

        predict_btn = tk.Button(btn_frame, text="  Predict  ",
                                font=btn_font, bg=ACCENT, fg=BTN_FG,
                                relief="flat", padx=12, pady=6,
                                activebackground="#b4befe",
                                command=self._predict)
        predict_btn.pack(side="left", padx=6)

        clear_btn = tk.Button(btn_frame, text="  Clear  ",
                              font=btn_font, bg=SURFACE, fg=FG,
                              relief="flat", padx=12, pady=6,
                              activebackground="#45475a",
                              command=self._clear)
        clear_btn.pack(side="left", padx=6)

        # Result area
        result_frame = tk.Frame(outer, bg=SURFACE, padx=20, pady=14)
        result_frame.pack(fill="x")

        self.digit_var = tk.StringVar(value="?")
        self.conf_var  = tk.StringVar(value="Draw a digit and click Predict")

        tk.Label(result_frame, textvariable=self.digit_var,
                 font=digit_font, bg=SURFACE, fg=ACCENT, width=3).pack()
        tk.Label(result_frame, textvariable=self.conf_var,
                 font=label_font, bg=SURFACE, fg=FG).pack(pady=(4, 8))

        # Confidence bars for all 10 digits
        bar_grid = tk.Frame(result_frame, bg=SURFACE)
        bar_grid.pack(fill="x")

        self.bars: dict[int, ttk.Progressbar] = {}
        self.bar_labels: dict[int, tk.Label] = {}

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Digit.Horizontal.TProgressbar",
                        troughcolor=BG, background=ACCENT, thickness=10)

        for digit in range(10):
            row = tk.Frame(bar_grid, bg=SURFACE)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=str(digit), font=label_font,
                     bg=SURFACE, fg=FG, width=2).pack(side="left")
            bar = ttk.Progressbar(row, style="Digit.Horizontal.TProgressbar",
                                  orient="horizontal", length=220,
                                  mode="determinate", maximum=100)
            bar.pack(side="left", padx=(4, 6))
            lbl = tk.Label(row, text="  0%", font=label_font,
                           bg=SURFACE, fg="#a6adc8", width=5)
            lbl.pack(side="left")
            self.bars[digit] = bar
            self.bar_labels[digit] = lbl

    # ── Drawing ──────────────────────────────────────────────────────────────

    def _reset_image(self):
        self._pil_image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), "white")
        self._draw = ImageDraw.Draw(self._pil_image)
        self._last_xy = None

    def _on_paint(self, event):
        x, y = event.x, event.y
        r = STROKE_WIDTH // 2
        self.canvas.create_oval(x-r, y-r, x+r, y+r,
                                fill="black", outline="black")
        self._draw.ellipse([x-r, y-r, x+r, y+r], fill="black")

        if self._last_xy:
            lx, ly = self._last_xy
            self.canvas.create_line(lx, ly, x, y,
                                    width=STROKE_WIDTH, fill="black",
                                    capstyle=tk.ROUND, joinstyle=tk.ROUND)
            self._draw.line([lx, ly, x, y],
                            fill="black", width=STROKE_WIDTH)
        self._last_xy = (x, y)

    def _on_release(self, _event):
        self._last_xy = None

    # ── Actions ──────────────────────────────────────────────────────────────

    def _predict(self):
        arr = canvas_to_mnist(self._pil_image)
        if arr.max() == 0:
            self.digit_var.set("?")
            self.conf_var.set("Canvas is empty — draw a digit first!")
            return

        probs = self.model.predict(arr, verbose=0)[0]
        predicted = int(np.argmax(probs))
        confidence = float(probs[predicted]) * 100

        self.digit_var.set(str(predicted))
        self.conf_var.set(f"Confidence: {confidence:.1f}%")

        for digit in range(10):
            pct = probs[digit] * 100
            self.bars[digit]["value"] = pct
            self.bar_labels[digit].config(text=f"{pct:5.1f}%")

    def _clear(self):
        self.canvas.delete("all")
        self._reset_image()
        self.digit_var.set("?")
        self.conf_var.set("Draw a digit and click Predict")
        for digit in range(10):
            self.bars[digit]["value"] = 0
            self.bar_labels[digit].config(text="  0%")


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = load_model()

    root = tk.Tk()
    app = DigitRecognizerApp(root, model)
    root.mainloop()
