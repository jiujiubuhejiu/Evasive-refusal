"""Entry point for the bounded P5 track."""
import argparse
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['prepare', 'freeze', 'qualify', 'worker', 'verify',
                                     'judge', 'labels', 'analyze', 'anchors'])
    p.add_argument('--config', default='configs/musique_forced_confidence_p5.json')
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=2)
    p.add_argument('--judge-name')
    a = p.parse_args()
    if a.command == 'prepare':
        from .data import prepare
        result = prepare(a.config)
    elif a.command in ['freeze', 'qualify', 'worker', 'verify']:
        from . import inference
        args = (a.config, a.shard, a.shards) if a.command == 'worker' else (a.config,)
        result = getattr(inference, a.command)(*args)
    elif a.command in ['judge', 'labels', 'anchors']:
        from . import judging
        args = (a.config, a.judge_name) if a.command == 'judge' else (a.config,)
        result = getattr(judging, a.command)(*args)
    else:
        from .analysis import analyze
        result = analyze(a.config)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
