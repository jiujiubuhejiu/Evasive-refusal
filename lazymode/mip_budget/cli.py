import argparse,json
from .common import CONFIG

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['census','prepare','freeze','worker','packet','audit','analyze','verify','judge']);p.add_argument('--config',default=CONFIG);p.add_argument('--shard',type=int,default=0);a=p.parse_args()
    if a.command in ['census','prepare','freeze']:
        from . import data
        result=getattr(data,a.command)(a.config)
    elif a.command=='worker':
        from .inference import worker
        result=worker(a.config,a.shard)
    else:
        from . import measurement,analysis
        target=measurement if a.command in ['packet','audit','judge'] else analysis
        result=getattr(target,a.command)(a.config)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
