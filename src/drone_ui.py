# src/drone_ui.py

import tkinter as tk
from tkinter import filedialog, messagebox
import threading
from drone_pipeline import run_drone_pipeline

# =========================
# GUI Functions
# =========================
def start_webcam():
    threading.Thread(target=run_drone_pipeline, args=(0,), daemon=True).start()

def upload_video():
    video_path = filedialog.askopenfilename(
        title="Select Video",
        filetypes=[("MP4 files", "*.mp4"), ("All files", "*.*")]
    )
    if video_path:
        threading.Thread(target=run_drone_pipeline, args=(video_path,), daemon=True).start()

def on_exit():
    if messagebox.askokcancel("Quit", "Do you want to quit?"):
        root.destroy()

# =========================
# Tkinter Window
# =========================
root = tk.Tk()
root.title("Drone Threat Detection UI")
root.geometry("300x200")
root.resizable(False, False)

# Title Label
tk.Label(root, text="Drone Threat Detection", font=("Arial", 14, "bold")).pack(pady=10)

# Buttons
tk.Button(root, text="Start Webcam", width=20, command=start_webcam).pack(pady=5)
tk.Button(root, text="Upload Video", width=20, command=upload_video).pack(pady=5)
tk.Button(root, text="Exit", width=20, command=on_exit).pack(pady=5)

# Run Tkinter main loop
root.protocol("WM_DELETE_WINDOW", on_exit)
root.mainloop()
