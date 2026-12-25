"""Native desktop app (Tkinter):  python apps/app_desktop.py"""

import threading
import tkinter as tk
from tkinter import filedialog, ttk

import cv2
from PIL import Image, ImageTk

from _common import load_recognizer


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CMAT-HOI sports action recognition")
        self.geometry("760x560")
        self.rec, self.frames, self.i = None, [], 0
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Open video...", command=self.open).pack(side="left")
        self.status = ttk.Label(top, text="Choose a video to classify.")
        self.status.pack(side="left", padx=10)
        self.canvas = ttk.Label(self)
        self.canvas.pack(pady=6)
        self.results = tk.Text(self, height=8, font=("Consolas", 10))
        self.results.pack(fill="x", padx=8)
        self.after(250, self.animate)

    def open(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")])
        if path:
            self.status.config(text="Analysing (first run loads the models)...")
            threading.Thread(target=self.run, args=(path,), daemon=True).start()

    def run(self, path):
        try:
            self.rec = self.rec or load_recognizer()
            r = self.rec.predict_video(path)
            frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in self.rec.annotated_frames(r)]
            self.after(0, self.show, r, frames)
        except Exception as e:                                       # surface errors in the UI
            self.after(0, lambda: self.status.config(text=f"Error: {e}"))

    def show(self, r, frames):
        self.frames, self.i = frames, 0
        self.status.config(text=f"{r['top'][0][0]}  ({100 * r['top'][0][1]:.1f}%)  in {r['seconds_total']:.1f}s")
        self.results.delete("1.0", "end")
        for c, p in r["top"]:
            self.results.insert("end", f"{c:<22}{100 * p:6.2f}%  {'#' * int(40 * p)}\n")
        if r["gates"]:
            self.results.insert("end", "gates: " + "  ".join(f"{k}={v:.2f}" for k, v in r["gates"].items()))

    def animate(self):
        if self.frames:
            img = Image.fromarray(self.frames[self.i % len(self.frames)]).resize((640, 360))
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.config(image=self.photo)
            self.i += 1
        self.after(250, self.animate)


if __name__ == "__main__":
    App().mainloop()
