"""Bounded stages for the approved synthetic-SER development screen."""
import argparse
import json


def main():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['prepare','verify','freeze','fit','qualify','worker','packet','seal-audit','interface','screen','analyze','guard'])
    p.add_argument('--config',required=True);p.add_argument('--phase',choices=['fit','qualification','screen'])
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    a=p.parse_args()
    if a.command in ['prepare','verify']:
        from . import data
        result=getattr(data,a.command)(a.config)
    elif a.command in ['freeze','fit','qualify','worker','screen']:
        from . import inference
        if a.command=='freeze':result=inference.freeze(a.config)
        elif a.command=='worker':result=inference.worker(a.config,a.phase,a.shard,a.shards)
        else:result=inference.stage(a.config,{'fit':'fit','qualify':'qualification','screen':'screen'}[a.command])
    elif a.command in ['packet','seal-audit','interface']:
        from . import measurement
        if a.command=='interface':result=measurement.interface(a.config)
        else:result=getattr(measurement,a.command.replace('-','_'))(a.config,a.phase)
    else:
        from . import analysis
        result=getattr(analysis,a.command)(a.config)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
