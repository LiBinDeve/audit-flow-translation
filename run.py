#!/usr/bin/env python
"""Entry point — translate all .xlsx files in input/."""
from __future__ import annotations

import sys
from pathlib import Path

import os
os.environ["NO_PROXY"] = "api.deepseek.com,dashscope.aliyuncs.com"
os.environ["no_proxy"] = os.environ["NO_PROXY"]

from translation_pipeline import TranslationPipeline


def main() -> None:
    input_dir = Path("input")
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    xlsx_files = sorted(input_dir.glob("*.xlsx"))
    if not xlsx_files:
        print("No .xlsx files found in input/")
        sys.exit(1)

    for xlsx in xlsx_files:
        out = output_dir / f"{xlsx.stem}_translated.xlsx"
        print(f"\n{'#' * 80}")
        print(f"# {xlsx.name}  →  {out.name}")
        print(f"{'#' * 80}")
        TranslationPipeline(input_path=xlsx, output_path=out, model="deepseek/deepseek-reasoner").run()


if __name__ == "__main__":
    main()
