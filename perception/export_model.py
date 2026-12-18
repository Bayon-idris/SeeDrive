import argparse

from ultralytics import YOLO

from perception.live import MODEL_PATH

parser = argparse.ArgumentParser(description="SeeDrive - export the detector")
parser.add_argument("--format", default="onnx", help="onnx, engine (TensorRT), ...")
parser.add_argument("--quantize", type=int, default=None, help="16 = FP16, 8 = INT8 (default: FP32)")
parser.add_argument("--batch", type=int, default=8, help="max batch size = max number of cameras")
args = parser.parse_args()

extra = {"quantize": args.quantize} if args.quantize else {}
if args.format == "engine":
    extra["device"] = 0                              # TensorRT engines are built on the GPU
model = YOLO(str(MODEL_PATH))
path = model.export(format=args.format, imgsz=960,   # same input size as the live pipeline
                    dynamic=True,                     # batch size can change (1 to N cameras)
                    batch=args.batch,                 # largest batch the model must accept
                    **extra)
print(f"[OK] Exported -> {path}")