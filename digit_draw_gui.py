# digit_draw_gui.py
#
# Improved version:
# - Crops the drawn digit
# - Centers it in 28x28
# - Then predicts

import tkinter as tk
from tkinter import messagebox

import numpy as np
from PIL import ImageGrab, Image, ImageOps
import tensorflow as tf
import os

# ------------- CONFIG -------------
MODEL_PATH = "mnist_cnn.h5"
CANVAS_WIDTH = 280   # big canvas, later resized to 28x28
CANVAS_HEIGHT = 280
BRUSH_SIZE = 12      # you can try 10 as well
BG_COLOR = "white"
FG_COLOR = "black"


class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Recognizer (MNIST)")

        # Load model
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror("Error", f"Model file '{MODEL_PATH}' not found.\nRun train_mnist_cnn.py first.")
            self.root.destroy()
            return

        self.model = tf.keras.models.load_model(MODEL_PATH)

        # Canvas
        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            bg=BG_COLOR
        )
        self.canvas.grid(row=0, column=0, columnspan=4, padx=10, pady=10)

        self.canvas.bind("<B1-Motion>", self.draw)

        # Buttons
        self.predict_button = tk.Button(self.root, text="Predict", command=self.predict_digit)
        self.predict_button.grid(row=1, column=0, pady=5, padx=5, sticky="ew")

        self.clear_button = tk.Button(self.root, text="Clear", command=self.clear_canvas)
        self.clear_button.grid(row=1, column=1, pady=5, padx=5, sticky="ew")

        # Label
        self.pred_label = tk.Label(self.root, text="Draw a digit (0-9) and click Predict", font=("Arial", 14))
        self.pred_label.grid(row=1, column=2, columnspan=2, pady=5, padx=5)

    # ----------------- Drawing -----------------
    def draw(self, event):
        x, y = event.x, event.y
        r = BRUSH_SIZE
        self.canvas.create_oval(
            x - r, y - r, x + r, y + r,
            fill=FG_COLOR, outline=FG_COLOR
        )

    def clear_canvas(self):
        self.canvas.delete("all")
        self.pred_label.config(text="Draw a digit (0-9) and click Predict")

    # ----------------- Preprocess -----------------
    def _grab_canvas_image(self):
        """Grab the canvas area as a Pillow Image (grayscale, inverted)."""
        self.canvas.update()

        # Absolute coordinates of canvas on screen
        x = self.root.winfo_rootx() + self.canvas.winfo_x()
        y = self.root.winfo_rooty() + self.canvas.winfo_y()
        x1 = x + self.canvas.winfo_width()
        y1 = y + self.canvas.winfo_height()

        img = ImageGrab.grab(bbox=(x, y, x1, y1))  # screenshot
        img = img.convert("L")                     # grayscale
        img = ImageOps.invert(img)                 # white digit, black bg (like MNIST)
        return img

    def _preprocess_for_mnist(self):
        """
        Convert the canvas drawing into a 28x28 centered digit,
        similar to MNIST style.
        Returns a (28, 28) float32 array in [0,1].
        """
        img = self._grab_canvas_image()

        # First rough resize to 28x28
        img = img.resize((28, 28), Image.Resampling.LANCZOS)
        arr = np.array(img)

        # Binarize to remove grey noise
        arr = np.where(arr > 50, 255, 0).astype("uint8")

        # Find bounding box of the digit
        coords = np.column_stack(np.where(arr > 0))

        if coords.size == 0:
            # Nothing drawn
            return np.zeros((28, 28), dtype="float32")

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        # Crop to bounding box
        cropped = arr[y_min:y_max + 1, x_min:x_max + 1]

        # Resize the cropped digit so that the longest side is 20
        cropped_pil = Image.fromarray(cropped)
        w, h = cropped_pil.size
        max_side = max(w, h)
        scale = 20 / max_side
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        cropped_pil = cropped_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)

        # Create a new 28x28 image and paste the 20x20 (or less) digit in the center
        final_img = Image.new("L", (28, 28), color=0)
        top_left_x = (28 - new_w) // 2
        top_left_y = (28 - new_h) // 2
        final_img.paste(cropped_pil, (top_left_x, top_left_y))

        final_arr = np.array(final_img).astype("float32") / 255.0
        return final_arr

    # ----------------- Predict -----------------
    def predict_digit(self):
        img_array = self._preprocess_for_mnist()

        # Add channel + batch dims: (28, 28) -> (1, 28, 28, 1)
        img_array = np.expand_dims(img_array, axis=-1)
        img_array = np.expand_dims(img_array, axis=0)

        preds = self.model.predict(img_array, verbose=0)
        predicted_class = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0])) * 100.0

        self.pred_label.config(
            text=f"Prediction: {predicted_class} (confidence: {confidence:.2f}%)"
        )


def main():
    root = tk.Tk()
    app = DigitApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
