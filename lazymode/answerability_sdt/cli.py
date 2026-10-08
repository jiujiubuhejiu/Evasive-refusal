"""Approved track CLI. Unimplemented phases fail rather than imply a pass."""
import argparse
import json
from .inventory import census
from .gate import close_input_gate, verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['census', 'close-input-gate', 'verify', 'guard'])
    p.add_argument('--config', required=True)
    args = p.parse_args()
    action = {'census': census, 'close-input-gate': close_input_gate, 'verify': verify, 'guard': verify}[args.command]
    print(json.dumps(action(args.config), indent=2))


if __name__ == '__main__':
    main()
