"""Publication layout pass over frozen results; no statistics or label changes.

The initial rendering and its frozen source/seal remain untouched. This adapter
only separates Figure A's legend from its caption before exporting the figure.
"""
import json
import zipfile
from pathlib import Path
from lazymode.evidence_steering.contracts import read,sha,immutable
from lazymode.rgb_anchor.analysis import guard,ARM_LABELS,identity
from lazymode.decision_frontier import plot


def main():
    config='configs/rgb_native_anchor_cycle37.json';root=Path('outputs/rgb_native_anchor_cycle37')
    verification=guard(config);original_save=plot.save
    def publication_save(fig,path):
        if path.name=='figure_A_correctness_plane':
            fig.legends[0].set_bbox_to_anchor((.5,.075))
        original_save(fig,path)
    plot.save=publication_save
    try:files=plot.render(read(root/'reports/results.json'),root/'figures_publication',['neutral','distractor','draft'],ARM_LABELS)
    finally:plot.save=original_save
    archive=root/'exports/rgb_cycle37_publication.zip'
    paths=[Path(p) for p in files]+list((root/'tables').glob('*.csv'))
    paths += [root/'reports'/name for name in ['results.json','verification.json','independent_arithmetic_audit.json','native_A_noncommit_probe_cases.jsonl']]
    paths += [root/'audit'/name for name in ['packet.jsonl','reviews.jsonl','mapping.jsonl','seal.json']]
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,p.relative_to(root))
        for p in identity():z.write(p,'code/'+p)
        for p in [config,__file__,'scripts/verify_rgb_native_anchor_cycle37.py']:z.write(p,'code/'+str(Path(p)))
        old=Path('outputs/rgb_criterion_cycle36')
        for folder in ['figures','tables']:
            for p in sorted((old/folder).glob('*')):
                if p.suffix in ['.png','.pdf','.svg','.csv']:z.write(p,'appendix_initial_Cycle36/'+str(p.relative_to(old)))
    manifest={'results_sha256':sha(root/'reports/results.json'),'analysis_manifest_sha256':sha(root/'analysis_manifest.json'),
              'presentation_script_sha256':sha(__file__),'presentation_change':'Figure A legend vertical position only; no recomputation',
              'artifacts':{p:sha(p) for p in files+[str(archive)]},'original_cycle36_preserved':verification['original_cycle36_preserved']}
    immutable(root/'reports/publication_seal.json',manifest)
    print(json.dumps({'archive':str(archive),'figures':files},indent=2))

if __name__=='__main__':main()
