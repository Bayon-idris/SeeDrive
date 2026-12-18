import argparse

from perception.live import run
from perception.multi_live import run_multi


def main():
    parser = argparse.ArgumentParser(
        description="SeeDrive - real-time traffic analysis"
    )
    parser.add_argument(
        "--camera", default="cam_01", help="camera id from configs/cameras.yaml"
    )
    parser.add_argument(
        "--multi", action="store_true", help="every enabled camera at once, as a mosaic"
    )
    parser.add_argument(
        "--simulate", action="store_true", help="demo mode: wrong-way alerts"
    )
    parser.add_argument(
        "--save", action="store_true", help="record the display in outputs/"
    )
    args = parser.parse_args()

    if args.multi:
        run_multi(save=args.save)
    else:
        run(args.camera, simulate=args.simulate, save=args.save)


if __name__ == "__main__":
    main()
