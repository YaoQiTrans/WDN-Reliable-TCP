from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reliablewdn.hydraulics import generate

if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--opening", type=float, default=10.)
    ap.add_argument("networks", nargs="*", help="Network names, for example net2 or ky2")
    args=ap.parse_args()
    networks = args.networks
    if not networks:
        networks = [f"ky{i}" for i in range(1, 19)]
        if args.opening == 10:
            networks.insert(0, "net2")
    for network in networks:
        generate(network,args.opening)
