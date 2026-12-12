import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DEPS = Path(__file__).parent / ".deps"
if LOCAL_DEPS.is_dir():
    sys.path.insert(0, str(LOCAL_DEPS))

from .geography import BOUNDARY


def main():
    parser = argparse.ArgumentParser(description="US-Accidents 全量州级和格网空间分析")
    parser.add_argument("stage", nargs="?", default="all", choices=["all", "scan", "render", "verify"])
    parser.add_argument("--input", type=Path, default=ROOT / "Data_Preparation" / "03_Cleaned_Data.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "可视化输出" / "空间分析输出")
    parser.add_argument("--boundary", type=Path, default=BOUNDARY)
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--independent", action="store_true", help="核验时另读原 CSV，独立核对分层计数和州分位数")
    args = parser.parse_args()
    if args.chunksize < 1:
        parser.error("--chunksize 必须为正数")
    if args.stage in {"all", "scan"}:
        from .analysis import scan

        scan(args.input, args.output, args.boundary, args.chunksize)
    if args.stage in {"all", "render"}:
        from .deliverables import render

        render(args.output, args.boundary)
    if args.stage in {"all", "verify"}:
        from .verify import verify

        verify(args.output, args.input if args.independent else None)


if __name__ == "__main__":
    main()
