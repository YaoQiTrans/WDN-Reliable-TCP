from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reliablewdn.hydraulics import generate

if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--opening", type=float, default=10.)
    ap.add_argument("networks", nargs="*", default=["net2"] + ["ky" + str(i) for i in range(1, 19)])
    args=ap.parse_args()
    for network in args.networks:
        generate(network,args.opening)
