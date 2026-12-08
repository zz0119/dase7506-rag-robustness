"""Validate source fidelity, isolation, nesting, ordering and model/gold separation."""
import argparse
import gzip
import json
from pathlib import Path
from common import ROOT, COUNTS, digest, normalize, answer_in, noise_filter_answers, text_of, read_jsonl, write_json

def validate(root):
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    raw_bytes = gzip.decompress((root/'raw/hotpot_dev_distractor.canonical.json.gz').read_bytes())
    source = {r['_id']:r for r in json.loads(raw_bytes)}
    check('canonical_source_hash', digest(raw_bytes) == manifest['source_snapshot_sha256'])
    check('compressed_source_hash', digest((root/'raw/hotpot_dev_distractor.canonical.json.gz').read_bytes()) == manifest['source_snapshot_compressed_sha256'])
    check('all_data_file_hashes', all(digest((root/f).read_bytes()) == h for f,h in manifest['data_sha256'].items()))
    check('manual_exclusion_config_hash',digest((root/'config/manual_exclusions.json').read_bytes())==manifest['manual_exclusions_sha256'])
    all_split_ids, all_split_questions, split_titles, split_texts = [], [], [], []
    checked_questions = checked_variants = checked_model_rows = 0
    for split in ('study_dev','study_test'):
        catalogs = read_jsonl(root/f'data/catalog/{split}.jsonl')
        golds = {g['question_id']:g for g in read_jsonl(root/f'data/gold/{split}.jsonl')}
        variants = read_jsonl(root/f'data/variants/{split}.jsonl')
        by_q = {q['question_id']:q for q in catalogs}
        ids = json.loads((root/f'data/splits/{split}_ids.json').read_text(encoding='utf-8'))
        check(split+'_ids_and_counts', set(ids)==set(by_q)==set(golds) and len(ids)==len(set(ids))==len(catalogs)==manifest['splits'][split]['questions'])
        assert not set(ids)&set(manifest['manual_excluded_questions'])
        all_split_ids.append(set(ids))
        all_split_questions.append({normalize(q['question']) for q in catalogs})
        split_titles.append({normalize(p['title']) for q in catalogs for p in q['paragraphs']})
        split_texts.append({digest(normalize(p['text']).encode()) for q in catalogs for p in q['paragraphs']})
        for qid, q in by_q.items():
            assert set(q) == {'question_id','question','paragraphs'}
            g, r = golds[qid], source[qid]
            assert q['question'] == r['question'] and g['answer'] == r['answer']
            assert normalize(g['answer']) not in ('yes','no','noanswer','')
            pmap = {p['paragraph_id']:p for p in q['paragraphs']}
            assert len(pmap)==len(q['paragraphs'])==8
            assert set(pmap)=={f'p{i:02d}' for i in range(1,9)}
            assert all(set(p)=={'paragraph_id','title','text'} for p in q['paragraphs'])
            assert len({normalize(p['title']) for p in pmap.values()})==8
            assert len({normalize(p['text']) for p in pmap.values()})==8
            eids, dids = g['evidence_paragraph_ids'], g['noise_paragraph_ids']
            assert len(eids)==2 and len(dids)==6 and not set(eids)&set(dids)
            assert set(eids+dids)==set(pmap)
            raw_context = dict(r['context'])
            for p in pmap.values():
                assert p['text'] == text_of(raw_context[p['title']])
            raw_e_titles = {t for t,_ in r['supporting_facts']}
            assert [pmap[i]['title'] for i in eids] == [t for t,_ in r['context'] if t in raw_e_titles]
            assert [(f['title'],f['sentence_index']) for f in g['supporting_facts']] == [tuple(x) for x in r['supporting_facts']]
            for f in g['supporting_facts']:
                assert f['text'] == raw_context[f['title']][f['sentence_index']]
                assert pmap[f['paragraph_id']]['title'] == f['title']
            assert g['noise_filter_answers']==noise_filter_answers(g['answer'], [pmap[i]['title'] for i in eids])
            assert not any(answer_in(a, pmap[i]['title']+' '+pmap[i]['text']) for a in g['noise_filter_answers'] for i in dids)
            assert all(pmap[i]['title'] not in raw_e_titles for i in dids)
            checked_questions += 1
        check(split+'_source_fidelity_evidence_completeness_noise_filter_neutral_ids', True)
        vmap = {v['variant_id']:v for v in variants}
        assert len(vmap)==len(variants)==len(catalogs)*10
        for qid in ids:
            g = golds[qid]
            e, noise = g['evidence_paragraph_ids'], g['noise_paragraph_ids']
            for n in COUNTS:
                for pos in (('begin',) if n==0 else ('begin','middle','end')):
                    v = vmap[f'{qid}__d{n}__{pos}']
                    order = v['paragraph_ids']
                    assert v['question_id']==qid and v['position']==pos and v['noise_count']==n
                    assert len(order)==2+n and len(set(order))==2+n
                    assert [i for i in order if i in e]==e
                    assert [i for i in order if i in noise]==noise[:n]
                    insertion = 0 if pos=='begin' else n//2 if pos=='middle' else n
                    assert order[insertion:insertion+2]==e
                    checked_variants += 1
        check(split+'_nested_noise_and_position_only_block_movement', True)
        for n in COUNTS:
            rows = read_jsonl(root/f'data/model/{split}_d{n}.jsonl')
            assert len(rows)==len(catalogs)
            assert {x['question_id'] for x in rows}==set(ids)
            for x in rows:
                assert set(x)=={'variant_id','question_id','question','noise_count','position','paragraphs'}
                assert x['noise_count']==n and x['position']=='begin'
                qid = x['question_id']
                assert x['question']==by_q[qid]['question']
                assert all(set(p)=={'paragraph_id','title','text'} for p in x['paragraphs'])
                assert [p['paragraph_id'] for p in x['paragraphs']]==vmap[x['variant_id']]['paragraph_ids']
                lookup = {p['paragraph_id']:p for p in by_q[qid]['paragraphs']}
                assert x['paragraphs']==[lookup[i] for i in vmap[x['variant_id']]['paragraph_ids']]
                checked_model_rows += 1
        check(split+'_model_exports_exact_and_whitelisted', True)
    check('cross_split_question_id_disjoint', not all_split_ids[0]&all_split_ids[1])
    check('cross_split_normalized_question_disjoint', not all_split_questions[0]&all_split_questions[1])
    check('cross_split_all_candidate_titles_disjoint', not split_titles[0]&split_titles[1])
    check('cross_split_all_candidate_normalized_text_hash_disjoint', not split_texts[0]&split_texts[1])
    provenance = read_jsonl(root/'data/provenance.jsonl')
    check('provenance_rows_unique',len(provenance)==checked_questions*8==len({(p['question_id'],p['paragraph_id']) for p in provenance}))
    for p in provenance:
        r = source[p['question_id']]
        t,s = r['context'][p['source_context_index']]
        assert t==p['source_title'] and s==p['source_sentences']
        assert p['source_sentence_indices']==list(range(len(s)))
        assert p['text_sha256']==digest(text_of(s).encode())
        assert p['role']==('support' if t in {f[0] for f in r['supporting_facts']} else 'noise')
    check('provenance_source_sentences_indices_roles', True)
    report = {'status':'PASS','check_count':len(checks), 'checks':checks,
        'questions_checked':checked_questions,'position_variants_checked':checked_variants,
        'model_export_rows_checked':checked_model_rows,'provenance_rows_checked':len(provenance),
        'semantic_review':'See reports/independent_review.json for limited manual-style inspection; not all 250 questions semantically certified.',
        'scope':'Structural and source-fidelity checks only. No LLM results, EM/F1, or actual token usage.'}
    write_json(root/'quality_report.json', report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    print(json.dumps(validate(p.parse_args().root), ensure_ascii=True, indent=2))
