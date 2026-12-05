"""Prepare the DynaCLIP loader inputs from the public Test of Time CSV splits."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


def prepare(directory):
    name = directory.name
    view = {"Charades": "", "CharadesEgo": "_only1st"}[name]
    output = directory / "initial_release_data"
    output.mkdir(exist_ok=True)
    for split in ("train", "val", "test"):
        source = "train" if split == "train" else "test"
        suffix = "" if split == "train" else f"-{split}-1k"
        filename = f"{name}_v1_{source}{view}-temporal-v1.0{suffix}.csv"
        frame = pd.read_csv(directory / "splits_public" / filename, dtype={"id": str})
        frame = frame.rename(columns={
            "id": "video", "desc": "description", "temporal_relation": "temporal_preposition",
        }, errors="raise")
        target = output / f"{name}_{split}.json"
        with TemporaryDirectory(dir=output) as temp:
            staged = Path(temp) / "split"
            if not target.exists():
                frame.to_json(staged, orient="records")
                staged.replace(target)
            if split != "train":
                subset = output / f"{name}_{split}_temporal_1k.csv"
                if not subset.exists():
                    frame[["video"]].to_csv(staged, index=False)
                    staged.replace(subset)
        print(f"{name} {split}: {len(frame):,} examples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Reads splits_public/ in each dataset and writes loader files under initial_release_data/.",
    )
    parser.add_argument("data_root", type=Path, help="Directory containing the extracted archives")
    parser.add_argument("datasets", nargs="+", choices=["Charades", "CharadesEgo"])
    args = parser.parse_args()
    for dataset in args.datasets:
        prepare(args.data_root / dataset)
