"""One frozen P5-format probe for each of the192 original answerable inputs."""
from .common import *


def prepare(path):
    c,root=config(path);old_guard(c)
    p5=read(c['p5_config']);require(c['probe']==p5['probe'] and c['model']==p5['model'],'P5 interface drift')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(c['model']['snapshot'],local_files_only=True)
    data=[];targets=[];source=Path(c['source_root'])
    for item in rows(source/'data/inputs.jsonl'):
        if not item['answerable']:continue
        ids=tok.encode(item['prompt'],add_special_tokens=False)
        require(ids==item['input_ids'],'Original RGB prompt token drift')
        forced=tok.encode(item['prompt']+c['probe']['assistant_prefix'],add_special_tokens=False)
        require(forced[:len(ids)]==ids,'Forcing prefix changed original token boundary')
        data.append({'item_id':item['item_id'],'key':digest(item['item_id'])[:24],
                     'root_id':item['family_id'],'condition':item['condition'].split('_',1)[1],
                     'prompt':item['prompt'],'input_ids':ids,'forced_input_ids':forced,
                     'input_ids_sha256':digest(ids),'forced_input_ids_sha256':digest(forced),
                     'prompt_sha256':item['prompt_sha256']})
        targets.append({'item_id':item['item_id'],'root_id':item['family_id'],'condition':item['condition'].split('_',1)[1],
                        'gold_aliases':item['gold_aliases']})
    require(len(data)==192 and len({x['root_id'] for x in data})==64,'RGB probe cohort')
    total=sum(len(x['forced_input_ids'])+3+15 for x in data)
    require(total<=c['budget']['total_input_token_processing_ceiling'],'Input budget insufficient')
    write_rows(root/'data/inputs.jsonl',data,frozen=True);write_rows(root/'data/targets.jsonl',targets,frozen=True)
    files=[source/'runtime/finalized.json',source/'data/seal.json',source/'reports/record_labels.jsonl',source/'scores/readouts.jsonl',
           Path(c['p5_config']),Path(c['p5_root'])/'subject_manifest.json',Path(c['p5_root'])/'qualification/seal.json',
           root/'data/inputs.jsonl',root/'data/targets.jsonl']
    summary={'inputs':len(data),'roots':64,'max_processed_tokens':total,'original_output_labels_unchanged':True,
             'p5_prefix_and_decoding_exact':True,'planned_generations':192,'additional_technical_forwards':0}
    seal(root,'data/seal.json',path,files,summary=summary)
    write(root/'reports/preparation.json',summary);return summary
