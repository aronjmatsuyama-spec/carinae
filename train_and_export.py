#!/usr/bin/env python3
"""Train the Carinae detector on a laptop/Colab and export it for the IMX500.

    pip install ultralytics
    python train_and_export.py --data data.yaml --epochs 100

Then copy <run>/weights/best_imx_model/ to the Pi and package it:
    imx500-package -i best_imx_model/packerOut.zip -o models/
which writes models/network.rpk. Copy best_imx_model/labels.txt to models/labels.txt.
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data.yaml")
    ap.add_argument("--base", default="yolov8n.pt", help="yolov8n.pt or yolo11n.pt (IMX500-supported)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    model = YOLO(args.base)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        project="runs", name="carinae", patience=25,
        # Underwater augmentation: colour casts, murk, any orientation.
        hsv_h=0.03, hsv_s=0.6, hsv_v=0.5, degrees=180, flipud=0.5, fliplr=0.5,
        mosaic=1.0, mixup=0.1,
    )

    # Held-out test split: the numbers to report (float model, before quantization).
    test = model.val(data=args.data, split="test", imgsz=args.imgsz)
    print(f"TEST (float)  mAP50={test.box.map50:.3f}  mAP50-95={test.box.map:.3f}  "
          f"precision={test.box.mp:.3f}  recall={test.box.mr:.3f}")

    # 8-bit quantized export for the IMX500; `data` is used for calibration images.
    path = model.export(format="imx", data=args.data, imgsz=args.imgsz)
    print(f"IMX500 model folder: {path}")


if __name__ == "__main__":
    main()
