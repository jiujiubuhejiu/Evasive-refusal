"""Approved track CLI. Unimplemented phases fail rather than imply a pass."""
import argparse
import json
from .inventory import census


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['census'])
    p.add_argument('--config', required=True)
    args = p.parse_args()
    print(json.dumps(census(args.config), indent=2))


if __name__ == '__main__':
    main()
