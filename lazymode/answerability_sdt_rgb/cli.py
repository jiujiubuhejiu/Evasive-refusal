"""Phase-specific RGB experiment commands; no implicit model launch."""
import argparse
import json
from .data import prepare,prepare_nq,refill,seal_inputs


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['prepare','prepare-nq','refill','seal-inputs'])
    p.add_argument('--config',required=True)
    args=p.parse_args()
    action={'prepare':prepare,'prepare-nq':prepare_nq,'refill':refill,'seal-inputs':seal_inputs}[args.command]
    print(json.dumps(action(args.config),indent=2))

if __name__=='__main__':main()
