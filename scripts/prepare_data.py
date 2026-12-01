import argparse
import json
from vtla.data import export_dataset

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--output", default="data/train")
    p.add_argument("--modality", choices=["vtla", "vla", "tla"], default="vtla")
    a = p.parse_args()
    print(json.dumps(export_dataset(a.raw, a.output, a.modality), indent=2))
