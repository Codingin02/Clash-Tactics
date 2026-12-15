from dataclasses import dataclass
import sys

import cv2
import numpy as np
from PIL import Image, ImageGrab

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    import ctypes
    import ctypes.wintypes as wt

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    kernel32 = ctypes.windll.kernel32
    dwmapi = ctypes.windll.dwmapi

    DWMWA_CLOAKED = 14
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PW_CLIENTONLY_RENDERFULL = 3

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wt.DWORD),
            ("biWidth", wt.LONG),
            ("biHeight", wt.LONG),
            ("biPlanes", wt.WORD),
            ("biBitCount", wt.WORD),
            ("biCompression", wt.DWORD),
            ("biSizeImage", wt.DWORD),
            ("biXPelsPerMeter", wt.LONG),
            ("biYPelsPerMeter", wt.LONG),
            ("biClrUsed", wt.DWORD),
            ("biClrImportant", wt.DWORD),
        ]


SYSTEM_TITLES = {
    "Program Manager",
    "Windows Input Experience",
    "Default IME",
    "MSCTFIME UI",
    "Settings",
}


@dataclass
class WindowInfo:
    """Metadata for an open desktop application window."""

    hwnd: int
    process: str
    title: str
    width: int
    height: int

    def label(self) -> str:
        proc = self.process.replace(".exe", "") if self.process else "app"
        short_title = self.title if len(self.title) <= 52 else self.title[:49] + "..."
        return f"[{proc}] {short_title} ({self.width}x{self.height})"


def enable_dpi_awareness() -> None:
    """Enable per-monitor DPI awareness on Windows so pixel sizes match physical screen."""
    if not IS_WINDOWS:
        return
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def _get_process_name(hwnd: int) -> str:
    pid = wt.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(260)
        size = wt.DWORD(260)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.split("\\")[-1]
        return ""
    finally:
        kernel32.CloseHandle(handle)


def list_open_windows(exclude_titles: tuple[str, ...] = ("Clash-Tactics",)) -> list[WindowInfo]:
    """List visible, non-minimized, non-cloaked desktop windows in Z-order."""
    if not IS_WINDOWS:
        return []

    enable_dpi_awareness()
    results: list[WindowInfo] = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def enum_cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        cloaked = wt.DWORD(0)
        dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        if cloaked.value != 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title or title in SYSTEM_TITLES:
            return True
        if any(title.startswith(prefix) for prefix in exclude_titles):
            return True

        rect = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        w, h = rect.right - rect.left, rect.bottom - rect.top
        if w < 120 or h < 120:
            return True

        results.append(
            WindowInfo(
                hwnd=int(hwnd),
                process=_get_process_name(hwnd),
                title=title,
                width=int(w),
                height=int(h),
            )
        )
        return True

    user32.EnumWindows(enum_cb, 0)
    return results


def find_window_by_keyword(
    keyword: str, exclude_titles: tuple[str, ...] = ("Clash-Tactics",)
) -> WindowInfo | None:
    """Find the top matching window whose title or process contains keyword (case-insensitive)."""
    needle = keyword.strip().lower()
    if not needle:
        return None
    for win in list_open_windows(exclude_titles=exclude_titles):
        if needle in win.title.lower() or needle in win.process.lower():
            return win
    return None


def _minimized_placeholder() -> np.ndarray:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:] = (24, 24, 28)
    cv2.putText(
        frame,
        "Jendela target di-minimize",
        (135, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (80, 210, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Buka kembali jendela aplikasi atau tekan W untuk ganti",
        (68, 205),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (225, 225, 230),
        1,
        cv2.LINE_AA,
    )
    return frame


def capture_window_bgr(hwnd: int) -> np.ndarray | None:
    """Capture the client area of a specific Win32 window as contiguous BGR ndarray."""
    if not IS_WINDOWS or not hwnd or not user32.IsWindow(hwnd):
        return None
    if user32.IsIconic(hwnd):
        return _minimized_placeholder()

    rect = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w, h = int(rect.right - rect.left), int(rect.bottom - rect.top)
    if w <= 0 or h <= 0:
        return None

    bgr: np.ndarray | None = None
    hdc = user32.GetDC(hwnd)
    if hdc:
        mem_dc = gdi32.CreateCompatibleDC(hdc)
        bmp = gdi32.CreateCompatibleBitmap(hdc, w, h) if mem_dc else None
        old_bmp = gdi32.SelectObject(mem_dc, bmp) if (mem_dc and bmp) else None
        try:
            if mem_dc and bmp:
                ok = user32.PrintWindow(hwnd, mem_dc, PW_CLIENTONLY_RENDERFULL)
                if ok:
                    bmi = BITMAPINFOHEADER(
                        biSize=ctypes.sizeof(BITMAPINFOHEADER),
                        biWidth=w,
                        biHeight=-h,
                        biPlanes=1,
                        biBitCount=32,
                        biCompression=0,
                    )
                    raw = ctypes.create_string_buffer(w * h * 4)
                    got = gdi32.GetDIBits(mem_dc, bmp, 0, h, raw, ctypes.byref(bmi), 0)
                    if got > 0:
                        arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4))[:, :, :3].copy()
                        if arr.max() > 0:
                            bgr = arr
        finally:
            if old_bmp and mem_dc:
                gdi32.SelectObject(mem_dc, old_bmp)
            if bmp:
                gdi32.DeleteObject(bmp)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, hdc)

    if bgr is not None:
        return bgr

    # Fallback: capture exact client rectangle coordinates via ImageGrab
    pt = wt.POINT(0, 0)
    if user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        try:
            shot = ImageGrab.grab(bbox=(pt.x, pt.y, pt.x + w, pt.y + h))
            return cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
        except Exception:
            return None
    return None


def _pick_window_cli(windows: list[WindowInfo]) -> WindowInfo | None:
    if not windows:
        print("Tidak ada jendela aplikasi aktif yang terdeteksi.")
        return None
    print("\nPilih jendela aplikasi yang ingin dideteksi:")
    for i, win in enumerate(windows, 1):
        print(f"  [{i}] {win.label()}")
    try:
        choice = input("Nomor jendela (kosongkan untuk batal): ").strip()
    except EOFError:
        return None
    if not choice.isdigit():
        return None
    idx = int(choice) - 1
    return windows[idx] if 0 <= idx < len(windows) else None


def pick_window_gui(exclude_titles: tuple[str, ...] = ("Clash-Tactics",)) -> WindowInfo | None:
    """Show Zoom-style native window picker with live preview thumbnail."""
    if not IS_WINDOWS:
        print("Pemilihan jendela aplikasi hanya didukung di Windows.")
        return None

    try:
        import tkinter as tk
        from PIL import ImageTk
    except Exception:
        return _pick_window_cli(list_open_windows(exclude_titles=exclude_titles))

    try:
        root = tk.Tk()
    except tk.TclError:
        return _pick_window_cli(list_open_windows(exclude_titles=exclude_titles))

    root.title("Clash-Tactics — Pilih Jendela Aplikasi")
    root.configure(bg="#18191e")
    root.geometry("860x480")
    root.minsize(720, 400)
    root.attributes("-topmost", True)
    root.after(150, lambda: root.attributes("-topmost", False))

    selected: dict[str, WindowInfo | None] = {"win": None}
    windows_ref: list[WindowInfo] = []

    header = tk.Label(
        root,
        text="Pilih Jendela Aplikasi (hanya area jendela terpilih yang akan dideteksi)",
        bg="#18191e",
        fg="#f0f2f5",
        font=("Segoe UI", 11, "bold"),
        anchor="w",
        padx=14,
        pady=10,
    )
    header.pack(fill="x")

    body = tk.Frame(root, bg="#18191e")
    body.pack(fill="both", expand=True, padx=14, pady=(0, 10))

    left = tk.Frame(body, bg="#18191e")
    left.pack(side="left", fill="both", expand=True, padx=(0, 12))

    scrollbar = tk.Scrollbar(left)
    scrollbar.pack(side="right", fill="y")

    listbox = tk.Listbox(
        left,
        bg="#23252d",
        fg="#e6e8ec",
        selectbackground="#3a86ff",
        selectforeground="#ffffff",
        highlightthickness=1,
        highlightbackground="#343844",
        relief="flat",
        font=("Segoe UI", 10),
        activestyle="none",
        yscrollcommand=scrollbar.set,
    )
    listbox.pack(side="left", fill="both", expand=True)
    scrollbar.config(command=listbox.yview)

    right = tk.Frame(body, bg="#20222a", width=420, highlightthickness=1, highlightbackground="#343844")
    right.pack(side="right", fill="both")
    right.pack_propagate(False)

    preview_title = tk.Label(
        right,
        text="Preview Jendela",
        bg="#20222a",
        fg="#a0a6b3",
        font=("Segoe UI", 9, "bold"),
        pady=6,
    )
    preview_title.pack(fill="x")

    preview_lbl = tk.Label(
        right,
        text="Klik salah satu jendela\nuntuk melihat preview",
        bg="#14151a",
        fg="#8d93a1",
        font=("Segoe UI", 10),
    )
    preview_lbl.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def update_preview(_event=None):
        sel = listbox.curselection()
        if not sel:
            return
        win = windows_ref[sel[0]]
        preview_title.config(text=win.label())
        frame = capture_window_bgr(win.hwnd)
        if frame is None:
            preview_lbl.config(image="", text="Preview tidak tersedia")
            preview_lbl.image = None
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(rgb)
        pil_im.thumbnail((400, 310), Image.Resampling.BILINEAR)
        tk_img = ImageTk.PhotoImage(pil_im)
        preview_lbl.config(image=tk_img, text="")
        preview_lbl.image = tk_img

    def populate():
        listbox.delete(0, "end")
        windows_ref.clear()
        for win in list_open_windows(exclude_titles=exclude_titles):
            windows_ref.append(win)
            listbox.insert("end", win.label())
        if windows_ref:
            listbox.selection_set(0)
            update_preview()
        else:
            preview_title.config(text="Tidak ada jendela terbuka")
            preview_lbl.config(image="", text="Buka aplikasi / browser dulu lalu klik Refresh")
            preview_lbl.image = None

    def confirm(_event=None):
        sel = listbox.curselection()
        if sel:
            selected["win"] = windows_ref[sel[0]]
            root.destroy()

    def cancel(_event=None):
        selected["win"] = None
        root.destroy()

    listbox.bind("<<ListboxSelect>>", update_preview)
    listbox.bind("<Double-Button-1>", confirm)
    root.bind("<Return>", confirm)
    root.bind("<Escape>", cancel)
    root.protocol("WM_DELETE_WINDOW", cancel)

    footer = tk.Frame(root, bg="#18191e")
    footer.pack(fill="x", padx=14, pady=(0, 12))

    btn_refresh = tk.Button(
        footer,
        text="Refresh Daftar",
        command=populate,
        bg="#2d303b",
        fg="#f0f2f5",
        activebackground="#3a3e4d",
        activeforeground="#ffffff",
        relief="flat",
        font=("Segoe UI", 10),
        padx=14,
        pady=6,
        cursor="hand2",
    )
    btn_refresh.pack(side="left")

    btn_cancel = tk.Button(
        footer,
        text="Batal",
        command=cancel,
        bg="#2d303b",
        fg="#f0f2f5",
        activebackground="#3a3e4d",
        activeforeground="#ffffff",
        relief="flat",
        font=("Segoe UI", 10),
        padx=14,
        pady=6,
        cursor="hand2",
    )
    btn_cancel.pack(side="right", padx=(8, 0))

    btn_start = tk.Button(
        footer,
        text="Mulai Deteksi",
        command=confirm,
        bg="#2ea043",
        fg="#ffffff",
        activebackground="#3fb950",
        activeforeground="#ffffff",
        relief="flat",
        font=("Segoe UI", 10, "bold"),
        padx=18,
        pady=6,
        cursor="hand2",
    )
    btn_start.pack(side="right")

    populate()
    root.mainloop()
    return selected["win"]


def pick_file_gui() -> str | None:
    """Open native file dialog to pick an image or video file."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None

    try:
        root = tk.Tk()
    except tk.TclError:
        return None

    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Clash-Tactics — Pilih Gambar atau Video",
        filetypes=[
            ("Gambar & Video", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mkv *.mov"),
            ("Gambar", "*.jpg *.jpeg *.png *.bmp *.webp"),
            ("Video", "*.mp4 *.avi *.mkv *.mov"),
            ("Semua File", "*.*"),
        ],
    )
    root.destroy()
    return path if path else None


def pick_mode_launcher_gui() -> str | None:
    """Open A/B/C/D launcher menu so users can pick webcam, full screen, window, or file."""
    try:
        import tkinter as tk
    except Exception:
        return None

    try:
        root = tk.Tk()
    except tk.TclError:
        return None

    root.title("Clash-Tactics — Pilih Mode Deteksi")
    root.configure(bg="#18191e")
    root.geometry("540x330")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    root.after(150, lambda: root.attributes("-topmost", False))

    chosen: dict[str, str | None] = {"source": None}

    tk.Label(
        root,
        text="Pilih Sumber Deteksi Clash-Tactics",
        bg="#18191e",
        fg="#f0f2f5",
        font=("Segoe UI", 13, "bold"),
        pady=14,
    ).pack(fill="x")

    options = [
        ("A — Webcam ke HP (Kamera Laptop)", "0", "#2ea043"),
        ("B — Tangkap Layar Penuh (Entire / Full Screen)", "screen", "#1f6feb"),
        ("C — Pilih Jendela Aplikasi (Ala Zoom: Chrome / Mirror / Emulator)", "window", "#8957e5"),
        ("D — Pilih File Gambar atau Video dari Laptop", "file", "#d29922"),
    ]

    def select(src: str):
        chosen["source"] = src
        root.destroy()

    def cancel(_event=None):
        chosen["source"] = None
        root.destroy()

    for label, src, color in options:
        btn = tk.Button(
            root,
            text=label,
            command=lambda s=src: select(s),
            bg="#232630",
            fg="#f0f2f5",
            activebackground=color,
            activeforeground="#ffffff",
            highlightthickness=1,
            highlightbackground=color,
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
            padx=16,
            pady=11,
            cursor="hand2",
        )
        btn.pack(fill="x", padx=22, pady=5)

    root.bind("<Escape>", cancel)
    root.protocol("WM_DELETE_WINDOW", cancel)
    root.mainloop()
    return chosen["source"]
