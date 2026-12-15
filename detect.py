import argparse
from collections import Counter
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import ImageGrab
import torch
from ultralytics import YOLO

from window_capture import (
    capture_window_bgr,
    enable_dpi_awareness,
    find_window_by_keyword,
    pick_file_gui,
    pick_mode_launcher_gui,
    pick_window_gui,
)

DEFENSE_CLASSES = {
    "air_defense",
    "air_sweeper",
    "archer_tower",
    "bomb_hive",
    "bomb_tower",
    "cannon",
    "eagle_artillery",
    "firespitter",
    "inferno_tower",
    "monolith",
    "mortar",
    "multi_archer_tower",
    "multi_gear_tower",
    "revenge_tower",
    "ricochet_cannon",
    "scattershot",
    "spell_tower",
    "super_wiz_tower",
    "wizard_tower",
    "x_bow",
}

MINING_CLASSES = {
    "dark_elixir_drill",
    "dark_elixir_storage",
    "elixir_collector",
    "elixir_storage",
    "gold_mine",
    "gold_storage",
}

NON_DEFENSE_CLASSES = {
    "town_hall",
    "clan_castle",
    "pet_house",
    "barbarian_king",
    "archer_queen",
    "grand_warden",
    "royal_champion",
}

CATEGORY_ORDER = ["defense", "mining", "non-defense", "all"]

CATEGORY_META = {
    "defense": {
        "button": "1: Defense",
        "title": "Defense",
        "color": (70, 200, 90),
        "classes": DEFENSE_CLASSES,
    },
    "mining": {
        "button": "2: Mining",
        "title": "Mining",
        "color": (40, 190, 240),
        "classes": MINING_CLASSES,
    },
    "non-defense": {
        "button": "3: Non-Defense",
        "title": "Non-Defense",
        "color": (235, 175, 65),
        "classes": NON_DEFENSE_CLASSES,
    },
    "all": {
        "button": "4: Semua",
        "title": "Semua",
        "color": (200, 180, 210),
        "classes": DEFENSE_CLASSES | MINING_CLASSES | NON_DEFENSE_CLASSES,
    },
}

DISPLAY_NAMES = {
    "air_defense": "Air Def",
    "air_sweeper": "Sweeper",
    "archer_tower": "Archer Twr",
    "bomb_hive": "Bomb Hive",
    "bomb_tower": "Bomb Twr",
    "cannon": "Cannon",
    "eagle_artillery": "Eagle",
    "firespitter": "Firespitter",
    "inferno_tower": "Inferno",
    "monolith": "Monolith",
    "mortar": "Mortar",
    "multi_archer_tower": "Multi Archer",
    "multi_gear_tower": "Multi Gear",
    "revenge_tower": "Revenge Twr",
    "ricochet_cannon": "Ricochet",
    "scattershot": "Scatter",
    "spell_tower": "Spell Twr",
    "super_wiz_tower": "Super Wiz",
    "wizard_tower": "Wiz Twr",
    "x_bow": "X-Bow",
    "dark_elixir_drill": "DE Drill",
    "dark_elixir_storage": "DE Stor",
    "elixir_collector": "Elixir Coll",
    "elixir_storage": "Elixir Stor",
    "gold_mine": "Gold Mine",
    "gold_storage": "Gold Stor",
    "town_hall": "Town Hall",
    "clan_castle": "Clan Castle",
    "pet_house": "Pet House",
    "barbarian_king": "King",
    "archer_queen": "Queen",
    "grand_warden": "Warden",
    "royal_champion": "Champion",
}


def resolve_category_ids(model_names: dict[int, str]) -> dict[str, list[int]]:
    """Map category keys to sorted model class IDs present in the loaded weights."""
    resolved = {}
    for key in CATEGORY_ORDER:
        target_names = CATEGORY_META[key]["classes"]
        resolved[key] = sorted(cid for cid, cname in model_names.items() if cname in target_names)
    return resolved


def class_color(cls_id: int) -> tuple[int, int, int]:
    """Return a deterministic bright BGR color per class ID."""
    hue = int((cls_id * 37) % 180)
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_detections(frame: np.ndarray, boxes, model_names: dict[int, str], allowed_ids: set[int]):
    """Render crisp 2px boxes and compact tags filtered to allowed_ids."""
    annotated = frame.copy()
    counts: Counter = Counter()
    if boxes is None or len(boxes) == 0:
        return annotated, counts

    fh, fw = annotated.shape[:2]
    xyxy_list = boxes.xyxy.cpu().tolist()
    cls_list = boxes.cls.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()

    for (fx1, fy1, fx2, fy2), raw_cls, score in zip(xyxy_list, cls_list, conf_list):
        cid = int(raw_cls)
        if cid not in allowed_ids:
            continue
        raw_name = model_names[cid]
        label_name = DISPLAY_NAMES.get(raw_name, raw_name.replace("_", " ").title())
        counts[label_name] += 1

        x1 = max(0, min(fw - 1, int(round(fx1))))
        y1 = max(0, min(fh - 1, int(round(fy1))))
        x2 = max(0, min(fw - 1, int(round(fx2))))
        y2 = max(0, min(fh - 1, int(round(fy2))))

        color = class_color(cid)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        text = f"{label_name} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        pad_x, pad_y = 3, 2
        box_w = tw + pad_x * 2
        box_h = th + baseline + pad_y * 2

        tx1 = max(0, min(fw - box_w, x1))
        ty2 = y1 if y1 - box_h >= 0 else min(fh, y1 + box_h)
        ty1 = max(0, ty2 - box_h)

        cv2.rectangle(annotated, (tx1, ty1), (tx1 + box_w, ty2), color, -1)
        luminance = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        txt_color = (15, 15, 15) if luminance > 150 else (250, 250, 250)
        cv2.putText(
            annotated,
            text,
            (tx1 + pad_x, ty2 - baseline - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            txt_color,
            1,
            cv2.LINE_AA,
        )

    return annotated, counts


def draw_ui(
    frame: np.ndarray,
    active_mode: str,
    counts: Counter,
    conf: float,
    show_list: bool = True,
) -> list[tuple[str, int, int, int, int]]:
    """Draw compact top-left clickable category selector and optional count summary."""
    fh, fw = frame.shape[:2]
    button_rects: list[tuple[str, int, int, int, int]] = []

    bx = 10
    by = 10
    bh = 28
    gap = 6
    pad_x = 9

    # Draw semi-transparent button strip first
    rects_info = []
    for key in CATEGORY_ORDER:
        label = CATEGORY_META[key]["button"]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        bw = tw + pad_x * 2
        if bx + bw > fw - 8:
            break
        rects_info.append((key, label, bx, by, bx + bw, by + bh, th))
        bx += bw + gap

    overlay = frame.copy()
    for key, _, x1, y1, x2, y2, _ in rects_info:
        if key == active_mode:
            cv2.rectangle(overlay, (x1, y1), (x2, y2), CATEGORY_META[key]["color"], -1)
        else:
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (24, 24, 28), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    for key, label, x1, y1, x2, y2, th in rects_info:
        is_active = key == active_mode
        border_col = CATEGORY_META[key]["color"] if is_active else (110, 110, 120)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_col, 1)
        txt_col = (15, 15, 15) if is_active else (240, 240, 240)
        ty = y1 + (bh + th) // 2 - 1
        cv2.putText(frame, label, (x1 + pad_x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt_col, 1, cv2.LINE_AA)
        button_rects.append((key, x1, y1, x2, y2))

    if show_list:
        panel_x1, panel_y1 = 10, by + bh + 8
        panel_w = min(210, fw - 20)
        max_rows = max(0, (fh - panel_y1 - 44) // 20)
        top_items = counts.most_common(min(12, max_rows))
        panel_h = 26 + (len(top_items) * 20 if top_items else 20)

        if panel_y1 + panel_h < fh - 4 and panel_w >= 140:
            panel_overlay = frame.copy()
            cv2.rectangle(panel_overlay, (panel_x1, panel_y1), (panel_x1 + panel_w, panel_y1 + panel_h), (18, 18, 22), -1)
            cv2.addWeighted(panel_overlay, 0.72, frame, 0.28, 0, frame)
            cv2.rectangle(frame, (panel_x1, panel_y1), (panel_x1 + panel_w, panel_y1 + panel_h), CATEGORY_META[active_mode]["color"], 1)

            total = sum(counts.values())
            summary = f"{CATEGORY_META[active_mode]['title']}: {total} | Conf {conf:.2f}"
            cv2.putText(
                frame,
                summary,
                (panel_x1 + 8, panel_y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                CATEGORY_META[active_mode]["color"],
                1,
                cv2.LINE_AA,
            )

            if top_items:
                for i, (cls_name, qty) in enumerate(top_items):
                    y = panel_y1 + 38 + i * 20
                    cv2.putText(
                        frame,
                        f"{cls_name}: {qty}",
                        (panel_x1 + 10, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43,
                        (242, 242, 242),
                        1,
                        cv2.LINE_AA,
                    )
            else:
                cv2.putText(
                    frame,
                    "Tidak ada terdeteksi",
                    (panel_x1 + 10, panel_y1 + 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )

    return button_rects


def handle_mode_hotkey(key: int) -> str | None:
    """Return mode key for hotkeys 1..4, or None."""
    mapping = {
        ord("1"): "defense",
        ord("2"): "mining",
        ord("3"): "non-defense",
        ord("4"): "all",
    }
    return mapping.get(key)


def run_live_loop(model, mode_type: str, source_val, conf: float, imgsz: int, device, initial_mode: str):
    """Run real-time inference loop on webcam, full screen, specific window, or video."""
    win_name = "Clash-Tactics"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    cat_ids = resolve_category_ids(model.names)
    state = {"mode": initial_mode, "conf": conf, "show_list": True, "buttons": []}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for key, x1, y1, x2, y2 in state["buttons"]:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    state["mode"] = key
                    break

    cv2.setMouseCallback(win_name, on_mouse)

    cap = None
    target_hwnd = int(source_val) if mode_type == "window" else 0
    if mode_type == "webcam":
        cam_idx = int(source_val)
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_idx)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka webcam indeks: {cam_idx}")
    elif mode_type == "video":
        cap = cv2.VideoCapture(str(source_val))
        if not cap.isOpened():
            raise RuntimeError(f"Gagal membuka file video: {source_val}")

    try:
        while True:
            if mode_type == "screen":
                shot = ImageGrab.grab()
                frame = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
            elif mode_type == "window":
                frame = capture_window_bgr(target_hwnd)
                if frame is None:
                    print("Jendela target sudah ditutup. Silakan pilih jendela lain...")
                    new_win = pick_window_gui()
                    if new_win is None:
                        break
                    target_hwnd = new_win.hwnd
                    continue
            else:
                ok, frame = cap.read()
                if not ok:
                    break

            active_mode = state["mode"]
            allowed = set(cat_ids[active_mode])
            res = model.predict(
                frame,
                conf=state["conf"],
                imgsz=imgsz,
                device=device,
                classes=cat_ids[active_mode],
                verbose=False,
            )[0]

            annotated, counts = draw_detections(frame, res.boxes, model.names, allowed)
            state["buttons"] = draw_ui(annotated, active_mode, counts, state["conf"], state["show_list"])
            cv2.imshow(win_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif (new_mode := handle_mode_hotkey(key)) is not None:
                state["mode"] = new_mode
            elif key in (ord("w"), ord("W")) and mode_type in ("window", "screen"):
                new_win = pick_window_gui()
                if new_win is not None:
                    mode_type = "window"
                    target_hwnd = new_win.hwnd
            elif key in (ord("h"), ord("H")):
                state["show_list"] = not state["show_list"]
            elif key in (ord("+"), ord("=")):
                state["conf"] = min(0.90, round(state["conf"] + 0.05, 2))
            elif key in (ord("-"), ord("_")):
                state["conf"] = max(0.05, round(state["conf"] - 0.05, 2))
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


def show_interactive_image(model, img_path: Path, conf: float, imgsz: int, device, initial_mode: str):
    """Open interactive window for a single image with clickable Defense/Mining/Non-Defense/Semua."""
    frame = cv2.imread(str(img_path))
    if frame is None:
        raise FileNotFoundError(f"Gagal membaca gambar: {img_path}")

    win_name = "Clash-Tactics"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    cat_ids = resolve_category_ids(model.names)
    state = {"mode": initial_mode, "conf": conf, "show_list": True, "buttons": []}
    cached: dict[float, object] = {}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for key, x1, y1, x2, y2 in state["buttons"]:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    state["mode"] = key
                    break

    cv2.setMouseCallback(win_name, on_mouse)

    try:
        while True:
            cur_conf = state["conf"]
            if cur_conf not in cached:
                cached[cur_conf] = model.predict(
                    frame,
                    conf=cur_conf,
                    imgsz=imgsz,
                    device=device,
                    verbose=False,
                )[0]
            res = cached[cur_conf]
            active_mode = state["mode"]
            allowed = set(cat_ids[active_mode])

            annotated, counts = draw_detections(frame, res.boxes, model.names, allowed)
            state["buttons"] = draw_ui(annotated, active_mode, counts, cur_conf, state["show_list"])
            cv2.imshow(win_name, annotated)

            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            elif (new_mode := handle_mode_hotkey(key)) is not None:
                state["mode"] = new_mode
            elif key in (ord("h"), ord("H")):
                state["show_list"] = not state["show_list"]
            elif key in (ord("+"), ord("=")):
                state["conf"] = min(0.90, round(state["conf"] + 0.05, 2))
            elif key in (ord("-"), ord("_")):
                state["conf"] = max(0.05, round(state["conf"] - 0.05, 2))
    finally:
        cv2.destroyAllWindows()


def resolve_source(raw_source: str | None) -> tuple[str, object, bool] | None:
    """Resolve CLI/menu source into (mode_type, value, auto_show) or None if cancelled."""
    if raw_source is None or raw_source.strip().lower() in ("", "menu"):
        picked = pick_mode_launcher_gui()
        if picked is None:
            return None
        raw_source = picked

    s = raw_source.strip()
    sl = s.lower()
    auto_show = False

    if sl == "webcam" or s.isdigit():
        return "webcam", (0 if sl == "webcam" else int(s)), False

    if sl in ("screen", "fullscreen"):
        return "screen", None, False

    if sl == "window":
        win = pick_window_gui()
        return ("window", win.hwnd, False) if win is not None else None

    if sl.startswith("window:"):
        kw = s.split(":", 1)[1].strip()
        win = find_window_by_keyword(kw) if kw else None
        if win is None:
            print(f"Jendela '{kw}' tidak ditemukan, membuka pemilih jendela...")
            win = pick_window_gui()
        return ("window", win.hwnd, False) if win is not None else None

    if sl == "file":
        fp = pick_file_gui()
        if fp is None:
            return None
        s = fp
        sl = s.lower()
        auto_show = True

    if sl.endswith((".mp4", ".avi", ".mkv", ".mov")):
        return "video", s, False

    return "image_or_dir", s, auto_show


def main():
    """Run Clash-Tactics detector on webcam, full screen, specific window, video, or image."""
    enable_dpi_awareness()
    root = Path(__file__).resolve().parent
    default_model = root / "Model" / "clash_tactics.pt"

    parser = argparse.ArgumentParser(
        description="Clash-Tactics: Detector bangunan (A: Webcam, B: Full Screen, C: Pilih Jendela, D: File)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help=(
            "Sumber deteksi: kosong/'menu' (buka menu A/B/C/D), '0'/'webcam' (A: kamera ke HP), "
            "'screen' (B: layar penuh), 'window' atau 'window:<nama>' (C: jendela tertentu ala Zoom), "
            "'file' atau path gambar/folder/video (D)"
        ),
    )
    parser.add_argument("--model", type=Path, default=default_model, help="Path model .pt")
    parser.add_argument(
        "--mode",
        type=str,
        choices=CATEGORY_ORDER,
        default="defense",
        help="Kategori bangunan awal yang ditampilkan (default: defense)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold awal")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran gambar inferensi")
    parser.add_argument("--show", action="store_true", help="Tampilkan preview interaktif untuk gambar")
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Model belum ada: {args.model}. Jalankan train.py terlebih dahulu.")

    resolved = resolve_source(args.source)
    if resolved is None:
        print("Dibatalkan oleh pengguna.")
        return

    mode_type, source_val, auto_show = resolved
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.model))

    if mode_type in ("webcam", "screen", "window", "video"):
        run_live_loop(model, mode_type, source_val, args.conf, args.imgsz, device, args.mode)
        return

    src_path = Path(str(source_val))
    if (args.show or auto_show) and src_path.is_file():
        show_interactive_image(model, src_path, args.conf, args.imgsz, device, args.mode)
        return

    cat_ids = resolve_category_ids(model.names)
    allowed = set(cat_ids[args.mode])
    out_dir = root / "Result" / "predict_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = model.predict(
        source=str(source_val),
        conf=args.conf,
        imgsz=args.imgsz,
        device=device,
        classes=cat_ids[args.mode],
        verbose=False,
    )
    for res in results:
        annotated, counts = draw_detections(res.orig_img, res.boxes, model.names, allowed)
        draw_ui(annotated, args.mode, counts, args.conf, show_list=True)
        out_name = Path(res.path).name
        cv2.imwrite(str(out_dir / out_name), annotated)

    print(f"Selesai memproses {len(results)} gambar ({args.mode}) -> {out_dir}")


if __name__ == "__main__":
    main()
