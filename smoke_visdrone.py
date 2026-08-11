"""Smoke test: verify the VisDrone pipeline runs end-to-end on the local GPU.

Trains one epoch on a small fraction of the data, then validates.
"""

from ultralytics import YOLO


def main():
    model = YOLO("yolo26n.pt")
    model.train(
        data="VisDrone.yaml",
        epochs=1,
        fraction=0.03,  # ~194 of 6471 train images
        imgsz=640,
        batch=8,
        workers=4,
        device=0,
        project="runs/smoke",
        name="visdrone",
        exist_ok=True,
        plots=False,
    )


if __name__ == "__main__":
    main()
