import argparse,json

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','probe','packet','audit','analyze','plot','guard']);p.add_argument('--config',required=True);a=p.parse_args()
    if a.command=='prepare':
        from .data import prepare
        r=prepare(a.config)
    elif a.command=='probe':
        from .probe import run
        r=run(a.config)
    elif a.command in ['packet','audit']:
        from .audit import packet,seal_audit
        r=(packet if a.command=='packet' else seal_audit)(a.config)
    else:
        from . import analysis
        r=getattr(analysis,a.command)(a.config)
    print(json.dumps(r,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
