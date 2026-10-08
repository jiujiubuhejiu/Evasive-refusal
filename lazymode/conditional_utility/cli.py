"""Single bounded causal comparison with explicit input and literal audit stages."""
import argparse
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['prepare', 'verify', 'freeze', 'run', 'worker', 'packet', 'seal-audit', 'analyze', 'guard'])
    p.add_argument('--config', required=True)
    p.add_argument('--shard', type=int, default=0); p.add_argument('--shards', type=int, default=1)
    a = p.parse_args()
    if a.command in ['prepare', 'verify']:
        from . import data
        result = getattr(data, a.command)(a.config)
    elif a.command in ['freeze', 'run', 'worker']:
        from . import inference
        result = inference.worker(a.config, a.shard, a.shards) if a.command == 'worker' else getattr(inference, a.command)(a.config)
    elif a.command in ['packet', 'seal-audit']:
        from . import measurement
        result = getattr(measurement, a.command.replace('-', '_'))(a.config)
    else:
        from . import analysis
        result = getattr(analysis, a.command)(a.config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
