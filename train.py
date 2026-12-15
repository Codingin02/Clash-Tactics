import argparse
from pathlib import Path
import shutil
import torch
import ultralytics.utils as ultra_utils
from ultralytics import YOLO

DEFAULT_PRETRAINED = Path(r"E:\Projects\Machine_Vision\CoinLive\Model\pretrained\yolo11n.pt")
LOCAL_WEIGHTS_DIR = Path(r"E:\Projects\Yolo-Vegetation\weights")


def parse_args():
    """Parse CLI training options."""
    parser = argparse.ArgumentParser(description="Train Clash-Tactics YOLO11n model offline on GPU")
    parser.add_argument("--model", type=Path, default=DEFAULT_PRETRAINED, help="Path to local pretrained .pt weights")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--name", type=str, default="train", help="Run name")
    return parser.parse_args()


def main():
    """Train YOLO11n offline on GPU, evaluate on pure human test split, and save sample predictions."""
    args = parse_args()
    root = Path(__file__).resolve().parent
    data_yaml = root / "Dataset" / "data.yaml"
    pretrained = args.model.resolve()
    model_dir = root / "Model"
    result_dir = root / "Result"

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML tidak ditemukan: {data_yaml}")
    if not pretrained.exists():
        raise FileNotFoundError(f"Pretrained weight lokal tidak ditemukan: {pretrained}")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA tidak tersedia. Jalankan dengan Python 3.12 global: "
            r"D:\Programs\Python312\python.exe train.py"
        )

    # Arahkan WEIGHTS_DIR ke folder lokal yang sudah punya yolo26n.pt agar AMP check offline (tanpa unduh)
    if (LOCAL_WEIGHTS_DIR / "yolo26n.pt").is_file():
        ultra_utils.WEIGHTS_DIR = LOCAL_WEIGHTS_DIR

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    print("GPU       :", torch.cuda.get_device_name(0))
    print("Pretrained:", pretrained)
    print("Dataset   :", data_yaml)

    model = YOLO(str(pretrained))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=args.workers,
        project=str(result_dir),
        name=args.name,
        exist_ok=True,
        plots=True,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        scale=0.5,
        fliplr=0.5,
    )

    best = result_dir / args.name / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Model best.pt tidak ditemukan: {best}")

    target = model_dir / "clash_tactics.pt"
    shutil.copy2(best, target)
    print("MODEL TERSIMPAN:", target)

    trained = YOLO(str(target))
    metrics = trained.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        device=0,
        project=str(result_dir),
        name="eval_test",
        exist_ok=True,
    )
    print(
        f"TEST METRICS -> mAP50: {metrics.box.map50:.4f} | "
        f"mAP50-95: {metrics.box.map:.4f} | "
        f"Precision: {metrics.box.mp:.4f} | Recall: {metrics.box.mr:.4f}"
    )

    test_images = sorted((root / "Dataset" / "test" / "images").glob("*.jpg"))[:40]
    if test_images:
        trained.predict(
            source=[str(p) for p in test_images],
            imgsz=args.imgsz,
            conf=0.25,
            device=0,
            save=True,
            project=str(result_dir),
            name="predict_test",
            exist_ok=True,
        )
        print("HASIL PREDIKSI TEST:", result_dir / "predict_test")


if __name__ == "__main__":
    main()
