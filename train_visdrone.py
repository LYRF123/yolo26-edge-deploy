"""Train a YOLO26n baseline on VisDrone for the edge-deployment pipeline.

Small model on purpose: this baseline exists to be exported, quantized and
benchmarked on-device, so parameter count and latency matter more than mAP.
"""

from ultralytics import YOLO


def main():
    model = YOLO("yolo26n.pt")
    model.train(
        data="VisDrone.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        workers=4,
        device=0,
        name="yolo26n_e30",
        exist_ok=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
