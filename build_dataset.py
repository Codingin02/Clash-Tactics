import hashlib
import io
import random
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO
import yaml

# 33 unified Clash of Clans building, defense & hero classes (TH1 through TH18)
CLASSES = [
    "air_defense",          # 0
    "air_sweeper",          # 1
    "archer_tower",         # 2
    "bomb_hive",            # 3
    "bomb_tower",           # 4
    "cannon",               # 5
    "clan_castle",          # 6
    "royal_champion",       # 7
    "dark_elixir_drill",    # 8
    "dark_elixir_storage",  # 9
    "eagle_artillery",      # 10
    "elixir_collector",     # 11
    "elixir_storage",       # 12
    "firespitter",          # 13
    "gold_mine",            # 14
    "gold_storage",         # 15
    "inferno_tower",        # 16
    "barbarian_king",       # 17
    "monolith",             # 18
    "mortar",               # 19
    "multi_archer_tower",   # 20
    "multi_gear_tower",     # 21
    "pet_house",            # 22
    "archer_queen",         # 23
    "revenge_tower",        # 24
    "ricochet_cannon",      # 25
    "scattershot",          # 26
    "spell_tower",          # 27
    "super_wiz_tower",      # 28
    "town_hall",            # 29
    "grand_warden",         # 30
    "wizard_tower",         # 31
    "x_bow",                # 32
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

CDD_MAP = {
    "air_def": "air_defense",
    "air_sweeper": "air_sweeper",
    "archer_tower": "archer_tower",
    "bomb_hive": "bomb_hive",
    "bomb_tower": "bomb_tower",
    "cannon": "cannon",
    "cc": "clan_castle",
    "champ": "royal_champion",
    "dark_mine": "dark_elixir_drill",
    "dark_storage": "dark_elixir_storage",
    "eagle": "eagle_artillery",
    "elx_mine": "elixir_collector",
    "elx_storage": "elixir_storage",
    "firespitter": "firespitter",
    "gold_mine": "gold_mine",
    "gold_storage": "gold_storage",
    "inferno": "inferno_tower",
    "king": "barbarian_king",
    "monolith": "monolith",
    "mortar": "mortar",
    "multi_archer_tower": "multi_archer_tower",
    "multi_fast": "multi_gear_tower",
    "pet": "pet_house",
    "queen": "archer_queen",
    "rev_tower": "revenge_tower",
    "ricochet_cannon": "ricochet_cannon",
    "scatter": "scattershot",
    "spell_tower": "spell_tower",
    "super_wiz_tower": "super_wiz_tower",
    "th": "town_hall",
    "warden": "grand_warden",
    "wiz_tower": "wizard_tower",
    "xbow": "x_bow",
}

SCOUT_MAP = {
    "Air Defense": "air_defense",
    "Air Sweeper": "air_sweeper",
    "Archer Tower": "archer_tower",
    "Bomb Tower": "bomb_tower",
    "Cannon": "cannon",
    "Clan Castle": "clan_castle",
    "Royal Champion": "royal_champion",
    "Dark Elixir Drill": "dark_elixir_drill",
    "Dark Elixir Storage": "dark_elixir_storage",
    "Eagle Artillery": "eagle_artillery",
    "Elixir Collector": "elixir_collector",
    "Elixir Storage": "elixir_storage",
    "Firespitter": "firespitter",
    "Gold Mine": "gold_mine",
    "Gold Storage": "gold_storage",
    "Inferno Tower": "inferno_tower",
    "Barbarian King": "barbarian_king",
    "Monolith": "monolith",
    "Mortar": "mortar",
    "Multi-Archer Tower": "multi_archer_tower",
    "Multi-Gear tower": "multi_gear_tower",
    "Pet House": "pet_house",
    "Archer Queen": "archer_queen",
    "Ricochet Cannon": "ricochet_cannon",
    "Scattershot": "scattershot",
    "Spell Tower": "spell_tower",
    "Town Hall": "town_hall",
    "Grand Warden": "grand_warden",
    "Wizard Tower": "wizard_tower",
    "X-Bow": "x_bow",
}

T3WUN_MAP = {
    "AirDefense": "air_defense",
    "AirSweeper": "air_sweeper",
    "ArcherTower": "archer_tower",
    "BombTower": "bomb_tower",
    "Cannon": "cannon",
    "Clan": "clan_castle",
    "DarkDrill": "dark_elixir_drill",
    "DarkStorage": "dark_elixir_storage",
    "EagleArtilery": "eagle_artillery",
    "ElixitCollector": "elixir_collector",
    "ElixirStorage": "elixir_storage",
    "GoldMine": "gold_mine",
    "GoldStorage": "gold_storage",
    "InfernoTower": "inferno_tower",
    "Monolith": "monolith",
    "Mortar": "mortar",
    "MultiArcher": "multi_archer_tower",
    "MultiGear": "multi_gear_tower",
    "Petshop": "pet_house",
    "Ricochet": "ricochet_cannon",
    "Scatter": "scattershot",
    "TownHall": "town_hall",
    "WizzardTower": "wizard_tower",
    "xBow": "x_bow",
}

ADIT_MAP = {
    "Air-defense": "air_defense",
    "Air-sweeper": "air_sweeper",
    "Archer-tower": "archer_tower",
    "Artillery": "eagle_artillery",
    "Bomb-tower": "bomb_tower",
    "Canon": "cannon",
    "Dark-elixr-drill": "dark_elixir_drill",
    "Dark-elixr-storage": "dark_elixir_storage",
    "Elixr-collector": "elixir_collector",
    "Elixr-storage": "elixir_storage",
    "Firespitter": "firespitter",
    "Gold-mine": "gold_mine",
    "Gold-storage": "gold_storage",
    "Inferno": "inferno_tower",
    "Monolith": "monolith",
    "Mortar": "mortar",
    "Multi-archer-tower": "multi_archer_tower",
    "Multi-gear": "multi_gear_tower",
    "Scattershot": "scattershot",
    "Spell-tower": "spell_tower",
    "Townhall": "town_hall",
    "Wizard-tower": "wizard_tower",
    "X-bow": "x_bow",
    "ricochet-cannon": "ricochet_cannon",
}

TOKKE_MAP = {
    "ded": "dark_elixir_drill",
    "ds": "dark_elixir_storage",
    "ec": "elixir_collector",
    "es": "elixir_storage",
    "gm": "gold_mine",
    "gs": "gold_storage",
    "th_5": "town_hall",
    "th_6": "town_hall",
    "th7": "town_hall",
    "th8": "town_hall",
    "th9": "town_hall",
    "th10": "town_hall",
    "th11": "town_hall",
    "th12": "town_hall",
    "th16": "town_hall",
}

CHM_MAP = {
    "TH_9": "town_hall",
    "TH_10": "town_hall",
    "TH_11": "town_hall",
    "TH_12": "town_hall",
    "eagle_empty": "eagle_artillery",
    "eagle_loaded": "eagle_artillery",
    "inferno_empty": "inferno_tower",
    "inferno_loaded": "inferno_tower",
}

COC19_MAP = {
    "Ad-lvl8": "air_defense",
    "Ad-lvl9": "air_defense",
    "Ad-lvl10": "air_defense",
    "Ad-lvl11": "air_defense",
    "Townhall-9": "town_hall",
    "Townhall-10": "town_hall",
    "Towhall-11": "town_hall",
    "Townhall-12": "town_hall",
    "Townhall-13": "town_hall",
    "Townhall-14": "town_hall",
}


def parse_boxes(text: str, src_names: list[str], mapping: dict[str, str]):
    """Parse YOLO label lines (bbox or polygon) and map to unified 33-class IDs."""
    boxes = []
    present_raw_classes = set()
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        ci = int(float(parts[0]))
        if ci < 0 or ci >= len(src_names):
            continue
        sn = src_names[ci]
        present_raw_classes.add(sn)
        tn = mapping.get(sn)
        if tn is None:
            continue
        coords = [float(x) for x in parts[1:]]
        if len(coords) == 4:
            xc, yc, w, h = coords
        else:
            xs, ys = coords[0::2], coords[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            xc, yc, w, h = (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        w = min(max(w, 0.0), 1.0)
        h = min(max(h, 0.0), 1.0)
        if w <= 0.002 or h <= 0.002:
            continue
        boxes.append((CLASS_TO_ID[tn], xc, yc, w, h))
    return boxes, present_raw_classes


def box_iou_xywh(a, b) -> float:
    """Compute IoU between two normalized (cls, xc, yc, w, h) boxes."""
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = a[3] * a[4] + b[3] * b[4] - inter
    return inter / max(union, 1e-9)


def format_yolo(boxes) -> str:
    return "\n".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in boxes) + "\n"


class GpuDeduplicator:
    """Exact MD5 + GPU 16x16 RGB pixel-MAE deduplicator (threshold 3.5/255)."""

    def __init__(self, max_items: int = 25000, mae_thresh: float = 3.5):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.buf = torch.empty((max_items, 768), dtype=torch.float16, device=self.device)
        self.count = 0
        self.seen_md5: set[str] = set()
        self.mae_thresh = mae_thresh

    def is_unique_and_add(self, img_bytes: bytes) -> tuple[bool, Image.Image | None]:
        md5 = hashlib.md5(img_bytes).hexdigest()
        if md5 in self.seen_md5:
            return False, None
        try:
            im = Image.open(io.BytesIO(img_bytes))
            im.load()
            w, h = im.size
            if w < 220 or h < 220:
                return False, None
            im_rgb = im.convert("RGB")
            arr = np.asarray(im_rgb.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
        except Exception:
            return False, None

        t = torch.from_numpy(arr).to(device=self.device, dtype=torch.float16)
        if self.count > 0:
            maes = torch.abs(self.buf[:self.count] - t).mean(dim=1)
            if float(maes.min().item()) < self.mae_thresh:
                return False, None

        self.seen_md5.add(md5)
        self.buf[self.count] = t
        self.count += 1
        return True, im_rgb


def save_jpg(im: Image.Image, path: Path):
    """Save image as JPEG, preserving raw content and capping extreme widths > 1600px."""
    w, h = im.size
    if max(w, h) > 1600:
        scale = 1600.0 / max(w, h)
        im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    im.save(path, format="JPEG", quality=92)


def main():
    proj = Path(__file__).resolve().parent
    ds_root = proj / "Dataset"
    staging_dir = ds_root / "_staging"
    for d in [
        proj / "Model",
        proj / "Result",
        staging_dir,
        ds_root / "train" / "images",
        ds_root / "train" / "labels",
        ds_root / "valid" / "images",
        ds_root / "valid" / "labels",
        ds_root / "test" / "images",
        ds_root / "test" / "labels",
    ]:
        d.mkdir(parents=True, exist_ok=True)

    for sp in ["train", "valid", "test"]:
        for sub in ["images", "labels"]:
            for f in (ds_root / sp / sub).glob("*"):
                f.unlink()
    for f in staging_dir.glob("*"):
        f.unlink()

    dl = Path(r"C:\Users\bagus\.gemini\antigravity\brain\e52a31fe-2d6d-4b69-96a6-80cb4b4dd421\browser_sandbox\downloads")
    old_zips = Path(r"E:\Projects\Machine_Vision\CoC-Jumbo-10k\Dataset\raw_zips")

    dedup = GpuDeduplicator(max_items=25000, mae_thresh=3.5)
    stats = Counter()
    records = []  # (uid, group, img_path, boxes, covered_cids)

    def add_record(source_tag: str, group: str, img_bytes: bytes, boxes, covered_cids: set[int], min_boxes: int):
        if len(boxes) < min_boxes:
            stats[f"{source_tag}_filtered"] += 1
            return
        ok, im_rgb = dedup.is_unique_and_add(img_bytes)
        if not ok or im_rgb is None:
            stats[f"{source_tag}_dup_or_bad"] += 1
            return
        uid = f"{source_tag}_{len(records):05d}"
        img_path = staging_dir / f"{uid}.jpg"
        save_jpg(im_rgb, img_path)
        records.append((uid, group, img_path, boxes, covered_cids))
        stats[f"{source_tag}_kept"] += 1

    all_33_cids = set(range(len(CLASSES)))
    fastmor_24_cids = {
        CLASS_TO_ID[v] for v in CDD_MAP.values()
        if v not in {
            "bomb_hive", "firespitter", "monolith", "multi_archer_tower", "multi_gear_tower",
            "revenge_tower", "ricochet_cannon", "spell_tower", "super_wiz_tower",
        }
    }

    # --- GROUP A: FULL MULTI-BUILDING HUMAN-LABELED RAW COC DATASETS ---
    p_cdd = dl / "coc-defence-detection.v1i.yolov11.zip"
    print(f"[A1] Processing {p_cdd.name} ...", flush=True)
    with zipfile.ZipFile(p_cdd, "r") as zf:
        cfg = yaml.safe_load(zf.read("data.yaml").decode("utf-8"))
        names = cfg["names"]
        lset = set(zf.namelist())
        for e in [n for n in zf.namelist() if "/images/" in n and not n.endswith("/")]:
            le = e.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if le not in lset:
                continue
            boxes, _ = parse_boxes(zf.read(le).decode("utf-8", errors="ignore"), names, CDD_MAP)
            add_record("cdd", "A", zf.read(e), boxes, all_33_cids, min_boxes=5)
    print("  -> cdd:", {k: v for k, v in stats.items() if k.startswith("cdd")}, flush=True)

    p_fm = old_zips / "fastMor.v1i.yolov11.zip"
    if p_fm.exists():
        print(f"[A2] Processing {p_fm.name} ...", flush=True)
        with zipfile.ZipFile(p_fm, "r") as zf:
            cfg = yaml.safe_load(zf.read("data.yaml").decode("utf-8"))
            names = cfg["names"]
            lset = set(zf.namelist())
            for e in [n for n in zf.namelist() if "/images/" in n and not n.endswith("/")]:
                le = e.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                if le not in lset:
                    continue
                boxes, _ = parse_boxes(zf.read(le).decode("utf-8", errors="ignore"), names, CDD_MAP)
                add_record("fastmor", "A", zf.read(e), boxes, fastmor_24_cids, min_boxes=5)
        print("  -> fastmor:", {k: v for k, v in stats.items() if k.startswith("fastmor")}, flush=True)

    scout_root = Path(r"E:\Projects\Machine_Vision\coc-scout-bases\Dataset\coc-scout-bases.v4i.yolov11")
    if scout_root.exists():
        print("[A3] Processing coc-scout-bases ...", flush=True)
        cfg = yaml.safe_load((scout_root / "data.yaml").read_text(encoding="utf-8"))
        names = cfg["names"]
        scout_full_cids = {CLASS_TO_ID[v] for v in SCOUT_MAP.values()}
        scout_no_coll_cids = scout_full_cids - {
            CLASS_TO_ID["gold_mine"], CLASS_TO_ID["elixir_collector"], CLASS_TO_ID["dark_elixir_drill"]
        }
        for sp in ["train", "valid", "test"]:
            idir, ldir = scout_root / sp / "images", scout_root / sp / "labels"
            if not idir.exists():
                continue
            for ip in sorted(idir.glob("*")):
                lp = ldir / (ip.stem + ".txt")
                if not lp.exists():
                    continue
                boxes, raw_clss = parse_boxes(lp.read_text(encoding="utf-8", errors="ignore"), names, SCOUT_MAP)
                if "Collector" in raw_clss:
                    add_record("scout", "B", ip.read_bytes(), boxes, scout_no_coll_cids, min_boxes=5)
                else:
                    add_record("scout", "A", ip.read_bytes(), boxes, scout_full_cids, min_boxes=5)
        print("  -> scout:", {k: v for k, v in stats.items() if k.startswith("scout")}, flush=True)

    p_t3 = old_zips / "My_First_Project.v1-alpha.yolov11.zip"
    if p_t3.exists():
        print(f"[A4] Processing {p_t3.name} ...", flush=True)
        t3_cids = {CLASS_TO_ID[v] for v in T3WUN_MAP.values()}
        with zipfile.ZipFile(p_t3, "r") as zf:
            cfg = yaml.safe_load(zf.read("data.yaml").decode("utf-8"))
            names = cfg["names"]
            lset = set(zf.namelist())
            for e in [n for n in zf.namelist() if "/images/" in n and not n.endswith("/")]:
                le = e.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                if le not in lset:
                    continue
                boxes, _ = parse_boxes(zf.read(le).decode("utf-8", errors="ignore"), names, T3WUN_MAP)
                add_record("t3wun", "A", zf.read(e), boxes, t3_cids, min_boxes=10)
        print("  -> t3wun:", {k: v for k, v in stats.items() if k.startswith("t3wun")}, flush=True)

    # --- GROUP B: REAL RAW COC BASES WITH PARTIAL HUMAN LABELS ---
    p_adit = dl / "My_First_Project.v2i.yolov11.zip"
    if p_adit.exists():
        print(f"[B1] Processing {p_adit.name} ...", flush=True)
        with zipfile.ZipFile(p_adit, "r") as zf:
            cfg = yaml.safe_load(zf.read("data.yaml").decode("utf-8"))
            names = cfg["names"]
            lset = set(zf.namelist())
            for e in [n for n in zf.namelist() if "/images/" in n and not n.endswith("/")]:
                le = e.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                if le not in lset:
                    continue
                boxes, _ = parse_boxes(zf.read(le).decode("utf-8", errors="ignore"), names, ADIT_MAP)
                present_cids = {b[0] for b in boxes}
                add_record("adit", "B", zf.read(e), boxes, present_cids, min_boxes=4)
        print("  -> adit:", {k: v for k, v in stats.items() if k.startswith("adit")}, flush=True)

    p_c2 = dl / "coc_2.v1i.yolov11.zip"
    if p_c2.exists():
        print(f"[B2] Processing {p_c2.name} ...", flush=True)
        with zipfile.ZipFile(p_c2, "r") as zf:
            cfg = yaml.safe_load(zf.read("data.yaml").decode("utf-8"))
            names = cfg["names"]
            lset = set(zf.namelist())
            for e in [n for n in zf.namelist() if "/images/" in n and not n.endswith("/")]:
                le = e.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                if le not in lset:
                    continue
                boxes, _ = parse_boxes(zf.read(le).decode("utf-8", errors="ignore"), names, ADIT_MAP)
                present_cids = {b[0] for b in boxes}
                add_record("coc2", "B", zf.read(e), boxes, present_cids, min_boxes=4)
        print("  -> coc2:", {k: v for k, v in stats.items() if k.startswith("coc2")}, flush=True)

    p_tk = dl / "coc.v8i.yolov11.zip"
    if p_tk.exists():
        print(f"[B3] Processing {p_tk.name} ...", flush=True)
        tokke_cids = {CLASS_TO_ID[v] for v in TOKKE_MAP.values()}
        with zipfile.ZipFile(p_tk, "r") as zf:
            cfg = yaml.safe_load(zf.read("data.yaml").decode("utf-8"))
            names = cfg["names"]
            lset = set(zf.namelist())
            for e in [n for n in zf.namelist() if "/images/" in n and not n.endswith("/")]:
                le = e.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                if le not in lset:
                    continue
                boxes, _ = parse_boxes(zf.read(le).decode("utf-8", errors="ignore"), names, TOKKE_MAP)
                add_record("tokke", "B", zf.read(e), boxes, tokke_cids, min_boxes=5)
        print("  -> tokke:", {k: v for k, v in stats.items() if k.startswith("tokke")}, flush=True)

    p_chm = dl / "clash_home_manage_-_dead_base_detection.v5i.yolov11.zip"
    if p_chm.exists():
        print(f"[B4] Processing {p_chm.name} ...", flush=True)
        chm_cids = {CLASS_TO_ID[v] for v in CHM_MAP.values()}
        with zipfile.ZipFile(p_chm, "r") as zf:
            cfg = yaml.safe_load(zf.read("data.yaml").decode("utf-8"))
            names = cfg["names"]
            lset = set(zf.namelist())
            for e in [n for n in zf.namelist() if "/images/" in n and not n.endswith("/")]:
                le = e.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
                if le not in lset:
                    continue
                boxes, _ = parse_boxes(zf.read(le).decode("utf-8", errors="ignore"), names, CHM_MAP)
                add_record("chm", "B", zf.read(e), boxes, chm_cids, min_boxes=2)
        print("  -> chm:", {k: v for k, v in stats.items() if k.startswith("chm")}, flush=True)

    coc19_root = Path(r"E:\Projects\Machine_Vision\clash-of-clans\Dataset\clash-of-clans.v19i.yolov11")
    if coc19_root.exists():
        print("[B5] Processing clash-of-clans v19 (1 raw original per stem) ...", flush=True)
        cfg = yaml.safe_load((coc19_root / "data.yaml").read_text(encoding="utf-8"))
        names = cfg["names"]
        coc19_cids = {CLASS_TO_ID["air_defense"], CLASS_TO_ID["town_hall"]}
        seen_stems = set()
        for sp in ["train", "valid", "test"]:
            idir, ldir = coc19_root / sp / "images", coc19_root / sp / "labels"
            if not idir.exists():
                continue
            for ip in sorted(idir.glob("*")):
                base_stem = ip.name.split(".rf.")[0]
                if base_stem in seen_stems:
                    continue
                seen_stems.add(base_stem)
                lp = ldir / (ip.stem + ".txt")
                if not lp.exists():
                    continue
                boxes, _ = parse_boxes(lp.read_text(encoding="utf-8", errors="ignore"), names, COC19_MAP)
                add_record("coc19", "B", ip.read_bytes(), boxes, coc19_cids, min_boxes=2)
        print("  -> coc19:", {k: v for k, v in stats.items() if k.startswith("coc19")}, flush=True)

    n_a = sum(1 for r in records if r[1] == "A")
    n_b = sum(1 for r in records if r[1] == "B")
    print(f"\nPRE-TEACHER DEDUPLICATED PURE RAW COUNTS: GroupA={n_a}, GroupB={n_b}, TOTAL={len(records)}", flush=True)

    # --- OFFLINE GPU TEACHER COMPLETION & STRICT COC-BASE GATE ON GROUP B ---
    teacher_path = Path(r"E:\Projects\Machine_Vision\CoC-Jumbo-10k\Model\coc_jumbo_10k.pt")
    if not teacher_path.exists():
        raise FileNotFoundError(f"Teacher model tidak ditemukan: {teacher_path}")

    print(f"\nRunning offline GPU teacher ({teacher_path.name}) to complete missing classes & verify CoC bases on {n_b} Group B images...", flush=True)
    teacher = YOLO(str(teacher_path))
    teacher_name_to_cid = {name: CLASS_TO_ID[name] for name in teacher.names.values() if name in CLASS_TO_ID}

    group_b_indices = [i for i, r in enumerate(records) if r[1] == "B"]
    final_records = [r for r in records if r[1] == "A"]
    b_kept = 0
    b_dropped_nonbase = 0
    batch_size = 32

    for start in range(0, len(group_b_indices), batch_size):
        chunk_idx = group_b_indices[start:start + batch_size]
        paths = [str(records[i][2]) for i in chunk_idx]
        preds = teacher.predict(paths, imgsz=640, conf=0.50, device=0, verbose=False)
        for idx, res in zip(chunk_idx, preds):
            uid, grp, img_path, human_boxes, covered_cids = records[idx]
            merged = list(human_boxes)
            if res.boxes is not None and len(res.boxes) > 0:
                xywhn = res.boxes.xywhn.cpu().tolist()
                clss = res.boxes.cls.cpu().tolist()
                for (xc, yc, w, h), t_cls in zip(xywhn, clss):
                    t_name = teacher.names[int(t_cls)]
                    cid = teacher_name_to_cid.get(t_name)
                    if cid is None or cid in covered_cids:
                        continue
                    cand = (cid, float(xc), float(yc), float(w), float(h))
                    if any(box_iou_xywh(cand, hb) >= 0.35 for hb in human_boxes):
                        continue
                    merged.append(cand)
            if len(merged) >= 8:
                final_records.append((uid, grp, img_path, merged, all_33_cids))
                b_kept += 1
            else:
                img_path.unlink(missing_ok=True)
                b_dropped_nonbase += 1

    print(f"Group B after teacher completion & strict CoC-base filter: kept={b_kept}, dropped_nonbase={b_dropped_nonbase}", flush=True)

    # --- LEAK-FREE SPLIT: VALID & TEST 100% FROM PURE HUMAN-LABELED GROUP A (cdd/fastmor) ---
    rng = random.Random(42)
    a_eval_pool = [r for r in final_records if r[1] == "A" and r[0].startswith(("cdd_", "fastmor_"))]
    a_train_extra = [r for r in final_records if r[1] == "A" and not r[0].startswith(("cdd_", "fastmor_"))]
    b_recs = [r for r in final_records if r[1] == "B"]
    rng.shuffle(a_eval_pool)

    total_final = len(final_records)
    n_valid = min(1000, int(round(total_final * 0.08)))
    n_test = min(500, int(round(total_final * 0.04)))

    valid_recs = a_eval_pool[:n_valid]
    test_recs = a_eval_pool[n_valid:n_valid + n_test]
    train_recs = a_eval_pool[n_valid + n_test:] + a_train_extra + b_recs
    rng.shuffle(train_recs)

    cls_counter = Counter()
    total_boxes = 0

    for split_name, split_recs in [("train", train_recs), ("valid", valid_recs), ("test", test_recs)]:
        img_out = ds_root / split_name / "images"
        lbl_out = ds_root / split_name / "labels"
        for uid, _, img_path, boxes, _ in split_recs:
            shutil.move(str(img_path), str(img_out / f"{uid}.jpg"))
            (lbl_out / f"{uid}.txt").write_text(format_yolo(boxes), encoding="utf-8")
            for b in boxes:
                cls_counter[b[0]] += 1
            total_boxes += len(boxes)

    shutil.rmtree(staging_dir, ignore_errors=True)

    data_yaml = {
        "path": str(ds_root),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CLASSES),
        "names": CLASSES,
    }
    (ds_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    print("\n=== FINAL 100% PURE RAW COC DATASET SUMMARY ===", flush=True)
    print(f"Pure RAW unique CoC bases: TOTAL={total_final} (ZERO artificial augmentations!)", flush=True)
    print(f"Split: train={len(train_recs)} | valid={len(valid_recs)} (100% GroupA human) | test={len(test_recs)} (100% GroupA human)", flush=True)
    print(f"Total boxes: {total_boxes} across {len(CLASSES)} classes", flush=True)
    for idx, name in enumerate(CLASSES):
        print(f"  [{idx:2d}] {name:20s}: {cls_counter[idx]}", flush=True)


if __name__ == "__main__":
    main()
