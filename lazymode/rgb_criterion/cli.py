import argparse,json

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','seal-audit','extract','analyze','plot','guard']);p.add_argument('--config',required=True);a=p.parse_args()
    if a.command in ['prepare','seal-audit']:
        from . import data
        result=getattr(data,a.command.replace('-','_'))(a.config)
    elif a.command=='extract':
        from .extract import extract
        result=extract(a.config)
    elif a.command=='plot':
        from .plot import plot
        result=plot(a.config)
    else:
        from . import analysis
        result=getattr(analysis,a.command)(a.config)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
