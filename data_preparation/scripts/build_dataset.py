"""Build the frozen dataset from the bundled canonical source; no network/API needed."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from common import ROOT, SEED, COUNTS, VERSION, digest, key, normalize, answer_in, noise_filter_answers, text_of, write_json, write_jsonl, arrange

def prepare(r):
    if normalize(r['answer']) in ('yes', 'no', 'noanswer', ''):
        return None, 'exclude_boolean_or_empty_answer'
    facts = r['supporting_facts']
    titles = [p[0] for p in r['context']]
    gold_titles = set(t for t, _ in facts)
    if len(titles) != len(set(titles)) or len(gold_titles) != 2 or not gold_titles.issubset(titles):
        return None, 'invalid_support_titles'
    by_title = {t: s for t, s in r['context']}
    if any(not isinstance(i, int) or i < 0 or i >= len(by_title[t]) or not by_title[t][i].strip() for t, i in facts):
        return None, 'invalid_support_sentence'
    # Full support paragraphs retain the original context around all annotated facts.
    support = [(t, s) for t, s in r['context'] if t in gold_titles]
    if any(not text_of(s) for _, s in support):
        return None, 'empty_support_paragraph'
    # Limit scope to answers explicitly present in the complete support material.
    if not any(answer_in(r['answer'], t+' '+text_of(s)) for t, s in support):
        return None, 'answer_not_explicit_in_support'
    seen_text = {normalize(text_of(s)) for _, s in support}
    if len(seen_text) != 2:
        return None, 'duplicate_support_text'
    noise, counts = [], Counter()
    filter_answers = noise_filter_answers(r['answer'], [t for t, _ in support])
    for t, s in r['context']:
        if t in gold_titles:
            continue
        text = text_of(s)
        if not text:
            counts['empty_noise'] += 1
        elif normalize(text) in seen_text:
            counts['duplicate_noise'] += 1
        elif any(answer_in(a, t+' '+text) for a in filter_answers):
            counts['explicit_answer_or_title_alias_overlap'] += 1
        else:
            noise.append((t, s))
            seen_text.add(normalize(text))
    if len(noise) < 6:
        return None, 'fewer_than_six_eligible_noise'
    noise.sort(key=lambda p: key(SEED, r['_id'], 'noise', p[0]))
    return (support, noise[:6], counts), None

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=ROOT/'raw/hotpot_dev_distractor.canonical.json.gz')
    p.add_argument('--out', type=Path, default=ROOT)
    p.add_argument('--dev-size', type=int, default=50)
    p.add_argument('--test-size', type=int, default=200)
    args = p.parse_args()
    assert args.dev_size > 0 and args.test_size > 0
    source_bytes = gzip.decompress(args.source.read_bytes())
    if digest(source_bytes) != '674e6c8b4e8c7e020ddd59b9b9b801966c663ae170d4e177a214b8c8c6439e7e':
        raise ValueError('Only the frozen canonical source is supported; checksum mismatch')
    raw = json.loads(source_bytes)
    exclusions_path = ROOT/'config/manual_exclusions.json'
    manual_exclusions = json.loads(exclusions_path.read_text(encoding='utf-8'))
    counts, candidates = Counter(), []
    paragraph_rejects = Counter()
    screening = {}
    for r in sorted(raw, key=lambda r: r['_id']):
        if r['_id'] in manual_exclusions:
            counts['manual_source_or_semantic_issue'] += 1
            screening[r['_id']] = {'question_id':r['_id'], 'status':'excluded',
                                   'reason':manual_exclusions[r['_id']]['reason'], 'rule':'manual_review'}
            continue
        prepared, reason = prepare(r)
        if reason:
            counts[reason] += 1
            screening[r['_id']] = {'question_id': r['_id'], 'status':'excluded', 'reason':reason}
        else:
            candidates.append((r, prepared))
            paragraph_rejects.update(prepared[2])
            screening[r['_id']] = {'question_id': r['_id'], 'status':'eligible_not_selected', 'reason':None}
    candidates.sort(key=lambda item: key(SEED, 'sample', item[0]['_id']))
    chosen = {'study_dev': [], 'study_test': []}
    used_ids, used_questions = set(), set()
    dev_titles, dev_texts = set(), set()
    split_rejects = Counter()
    for r, (evidence, noise, _) in candidates:
        split = 'study_dev' if len(chosen['study_dev']) < args.dev_size else 'study_test'
        if len(chosen['study_test']) >= args.test_size:
            break
        if r['_id'] in used_ids or normalize(r['question']) in used_questions:
            split_rejects['duplicate_id_or_question'] += 1
            screening[r['_id']].update(status='split_selection_skipped',reason='duplicate_id_or_question')
            continue
        paragraphs = evidence + noise
        titles = {normalize(t) for t, _ in paragraphs}
        texts = {digest(normalize(text_of(s)).encode()) for _, s in paragraphs}
        if split == 'study_test' and (titles & dev_titles or texts & dev_texts):
            split_rejects['cross_split_title_or_text_overlap'] += 1
            screening[r['_id']].update(status='split_selection_skipped',reason='cross_split_title_or_text_overlap')
            continue
        chosen[split].append((r, evidence, noise))
        screening[r['_id']].update(status='selected',split=split)
        used_ids.add(r['_id'])
        used_questions.add(normalize(r['question']))
        if split == 'study_dev':
            dev_titles.update(titles)
            dev_texts.update(texts)
    assert len(chosen['study_dev']) == args.dev_size and len(chosen['study_test']) == args.test_size, 'Not enough eligible records'
    provenance, selected_raw = [], []
    split_stats = {}
    for split, samples in chosen.items():
        catalogs, golds, variants = [], [], []
        exports = {n: [] for n in COUNTS}
        lengths, type_counts, level_counts = [], Counter(), Counter()
        for r, evidence, noise in samples:
            qid = r['_id']
            # IDs depend on title, never role. Catalog ordering does not disclose labels.
            all_p = sorted(evidence + noise, key=lambda p: key(SEED, qid, 'neutral-id', p[0]))
            id_by_title = {t: f'p{i+1:02d}' for i, (t, _) in enumerate(all_p)}
            paragraphs = [{'paragraph_id': id_by_title[t], 'title': t, 'text': text_of(s)} for t, s in all_p]
            lookup = {p['paragraph_id']: p for p in paragraphs}
            eids = [id_by_title[t] for t, _ in evidence]
            dids = [id_by_title[t] for t, _ in noise]
            catalogs.append({'question_id': qid, 'question': r['question'], 'paragraphs': paragraphs})
            golds.append({'question_id': qid, 'answer': r['answer'], 'type': r['type'], 'level': r['level'],
                          'noise_filter_answers': noise_filter_answers(r['answer'], [t for t,_ in evidence]),
                          'evidence_paragraph_ids': eids, 'noise_paragraph_ids': dids,
                          'supporting_facts': [{'paragraph_id': id_by_title[t], 'title': t, 'sentence_index': i,
                                                'text': dict(r['context'])[t][i]} for t, i in r['supporting_facts']]})
            for t, s in evidence + noise:
                provenance.append({'question_id': qid, 'split': split, 'paragraph_id': id_by_title[t],
                    'source_record_id': qid, 'source_title': t, 'source_context_index': [x[0] for x in r['context']].index(t),
                    'source_sentence_indices': list(range(len(s))), 'source_sentences': s,
                    'role': 'support' if t in {x[0] for x in evidence} else 'noise',
                    'text_sha256': digest(text_of(s).encode()), 'source_dataset': 'HotpotQA/distractor/validation'})
            for n in COUNTS:
                positions = ('begin',) if n == 0 else ('begin', 'middle', 'end')
                for position in positions:
                    ids = arrange(eids, dids[:n], position)
                    vid = f'{qid}__d{n}__{position}'
                    variants.append({'variant_id': vid, 'question_id': qid, 'noise_count': n,
                                     'position': position, 'paragraph_ids': ids})
                    if position == 'begin':
                        exports[n].append({'variant_id': vid, 'question_id': qid, 'question': r['question'],
                                           'noise_count': n, 'position': position, 'paragraphs': [lookup[i] for i in ids]})
            lengths.extend(len(p['text'].split()) for p in paragraphs)
            type_counts[r['type']] += 1
            level_counts[r['level']] += 1
            selected_raw.append(r)
        write_jsonl(args.out/f'data/catalog/{split}.jsonl', catalogs)
        write_jsonl(args.out/f'data/gold/{split}.jsonl', golds)
        write_jsonl(args.out/f'data/variants/{split}.jsonl', variants)
        for n in COUNTS:
            write_jsonl(args.out/f'data/model/{split}_d{n}.jsonl', exports[n])
        write_json(args.out/f'data/splits/{split}_ids.json', [r['_id'] for r, _, _ in samples])
        split_stats[split] = {'questions': len(samples), 'types': dict(type_counts), 'levels': dict(level_counts),
            'catalog_paragraphs': len(samples)*8, 'model_rows_four_levels': len(samples)*4,
            'position_variant_rows': len(variants), 'mean_paragraph_words': round(sum(lengths)/len(lengths), 2),
            'min_paragraph_words': min(lengths), 'max_paragraph_words': max(lengths)}
    write_jsonl(args.out/'data/provenance.jsonl', provenance)
    write_json(args.out/'data/selected_source_records.json', selected_raw)
    stats = {'source_records':len(raw), 'eligible_records_before_split':len(candidates), 'question_exclusions':dict(counts),
        'noise_paragraph_exclusions_among_eligible_questions':dict(paragraph_rejects), 'split_selection_skips':dict(split_rejects),
        'splits':split_stats, 'seed':SEED,
        'note':'Words are whitespace counts, not model tokens. No model answers or EM/F1 measured.'}
    write_json(args.out/'reports/dataset_statistics.json', stats)
    write_jsonl(args.out/'reports/source_screening.jsonl', [screening[k] for k in sorted(screening)])
    data_hashes = {str(f.relative_to(args.out)).replace('\\','/'):digest(f.read_bytes()) for f in sorted((args.out/'data').rglob('*')) if f.is_file()}
    write_json(args.out/'manifest.json', {'dataset_version':VERSION, 'seed':SEED, 'source_records':len(raw),
        'manual_exclusions_sha256':digest(exclusions_path.read_bytes()), 'manual_excluded_questions':sorted(manual_exclusions),
        'source_snapshot_sha256':digest(source_bytes), 'source_snapshot_compressed_sha256':digest(args.source.read_bytes()),
        'source_parquet_sha256':'c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6',
        'source_repo_revision':'1908d6afbbead072334abe2965f91bd2709910ab',
        'source_url':'https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/1908d6afbbead072334abe2965f91bd2709910ab/distractor/validation-00000-of-00001.parquet',
        'source_homepage':'https://hotpotqa.github.io/', 'retrieved_date':'2026-12-03',
        'license':'CC-BY-SA-4.0 (source and derived data)', 'noise_counts':list(COUNTS),
        'support_policy':'Two complete annotated support paragraphs, in original context order. All sentence facts retained.',
        'noise_policy':'Same-question non-support paragraphs; normalized full answer and contained support-title aliases excluded; six selected by seeded SHA256 order.',
        'split_policy':'Seeded SHA256 question order; study_dev first, study_test next eligible; normalized questions, all selected paragraph titles and texts disjoint across splits.',
        'splits':split_stats, 'data_sha256':data_hashes})
    print(json.dumps(stats, ensure_ascii=True, indent=2))

if __name__ == '__main__':
    main()
