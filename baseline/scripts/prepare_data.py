"""Read-only verification and copy of member 1 inputs; never edit the source package."""
import argparse, json, shutil, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.core import ROOT, file_hash, read_jsonl, write_json

def prepare(source):
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    checks={name:file_hash(source/name)==expected for name,expected in manifest['data_sha256'].items()}
    if not all(checks.values()): raise ValueError('Member 1 data hashes do not match manifest')
    sums=json.loads((source/'SHA256SUMS.json').read_text(encoding='utf-8'))
    package_mismatches=[name for name,digest in sums.items() if file_hash(source/name)!=digest]
    for split,n in [('study_dev',50),('study_test',200)]:
        inputs=read_jsonl(source/f'data/model/{split}_d0.jsonl')
        gold=read_jsonl(source/f'data/gold/{split}.jsonl')
        gold_map={r['question_id']:r for r in gold}
        if len(inputs)!=n or len(gold_map)!=n: raise ValueError('Unexpected split size')
        for row in inputs:
            assert row['noise_count']==0 and row['position']=='begin'
            assert [p['paragraph_id'] for p in row['paragraphs']]==gold_map[row['question_id']]['evidence_paragraph_ids']
        for rel in [f'data/model/{split}_d0.jsonl',f'data/gold/{split}.jsonl',f'data/splits/{split}_ids.json']:
            dest=ROOT/rel; dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/rel,dest)
    dest=ROOT/'member1_metadata'; dest.mkdir(parents=True,exist_ok=True)
    readme = 'README_交接说明.md' if (source/'README_交接说明.md').is_file() else 'README.md'
    for rel in ['manifest.json','quality_report.json','docs/DATA_DICTIONARY.md','docs/SOURCES_AND_LICENSE.md',
                'docs/run_record.schema.json','docs/references.bib',readme]:
        shutil.copyfile(source/rel,dest/Path(rel).name)
    write_json(ROOT/'reports/data_verification.json',{'source_path':str(source),'source_manifest_sha256':file_hash(source/'manifest.json'),
          'data_version':manifest['dataset_version'],'all_manifest_data_hashes_match':all(checks.values()),
          'checks':checks,'package_sha256_mismatches':package_mismatches,
          'note':'All manifest data files match. Source left unchanged.',
          'copied_splits':{'study_dev':50,'study_test':200},'d0_policy':'Two complete annotated support documents; no extra non-support documents.'})
    print('Verified all manifest data hashes; copied 50 development and 200 test d0 records.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True)
    prepare(p.parse_args().source)
