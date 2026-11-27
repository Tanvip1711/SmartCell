"""Unified SmartCell command line.

    python -m smartcell classical [--input DIR] [--out DIR]   classical CV pipeline (Member 2)
    python -m smartcell malaria   [pipeline args...]          YOLOv8 + CNN malaria pipeline (Member 3)
    python -m smartcell app       [--host H] [--port P]       web demo app (Member 3)
    python -m smartcell check                                 environment / asset status
"""
import argparse
import importlib.util
import subprocess
import sys

from . import paths


def _cmd_classical(args):
    from .classical import run_folder

    inputs = [args.input] if args.input else [paths.SAMPLES_DIR / "malaria", paths.SAMPLES_DIR / "all"]
    out_root = args.out or (paths.CLASSICAL_RESULTS_DIR / "latest")
    status = 0
    for folder in inputs:
        folder = paths.Path(folder)
        if not folder.exists():
            print(f"Input folder not found: {folder}")
            status = 1
            continue
        run_folder(folder, paths.Path(out_root) / folder.name.lower(),
                   save_intermediates=not args.no_intermediates)
    return status


def _passthrough(script, extra):
    if not script.exists():
        print(f"Missing script: {script}")
        return 1
    return subprocess.call([sys.executable, str(script), *extra], cwd=str(paths.ROOT))


def _cmd_check(_args):
    def has(mod):
        return importlib.util.find_spec(mod) is not None

    def line(ok, label, detail=""):
        print(f"  [{'OK' if ok else '--'}] {label}{('  ' + detail) if detail else ''}")

    print(f"SmartCell root: {paths.ROOT}\n")
    print("Python packages")
    for mod, note in [("cv2", "classical pipeline"), ("numpy", "all"), ("PIL", "pipeline/app"),
                      ("tensorflow", "CNN / leukemia models"), ("ultralytics", "YOLOv8 detector"),
                      ("reportlab", "PDF reports")]:
        line(has(mod), mod, f"({note})")

    print("\nSample data")
    for sub in ("malaria", "all"):
        d = paths.SAMPLES_DIR / sub
        n = len([p for p in d.glob("*") if p.suffix.lower() in paths.IMAGE_EXTENSIONS]) if d.exists() else 0
        line(n > 0, f"data/samples/{sub}", f"{n} images")

    print("\nModel weights (not stored in git - see models/README.md)")
    for rel in ["models/malaria_cnn_finetuned_raw_best.keras", "models/malaria_cnn_best.keras",
                "models/all_idb_leukemia_best.keras", "results/yolo_malaria_run/weights/best.pt"]:
        line((paths.ROOT / rel).exists(), rel)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="smartcell", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("classical", help="run the classical image-processing pipeline")
    p.add_argument("--input", help="folder of images (default: data/samples/malaria and /all)")
    p.add_argument("--out", help="output folder (default: results/classical/latest)")
    p.add_argument("--no-intermediates", action="store_true", help="skip saving gray/blur/otsu/... images")
    p.set_defaults(func=_cmd_classical)

    sub.add_parser("malaria", help="run the two-stage YOLOv8 + CNN pipeline (extra args are forwarded)")
    sub.add_parser("app", help="launch the web demo app (extra args are forwarded)")
    sub.add_parser("check", help="show which dependencies and assets are available").set_defaults(func=_cmd_check)

    args, extra = parser.parse_known_args(argv)
    if args.command == "malaria":
        return _passthrough(paths.MALARIA_PIPELINE, extra)
    if args.command == "app":
        return _passthrough(paths.DEMO_APP, extra or ["--host", "127.0.0.1", "--port", "8501"])
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
