"""Create handoff tables and paper text from complete, actual baseline results."""
import csv, datetime, json, math, random, sys, zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baseline.core import ROOT, read_jsonl, write_json, file_hash

def wilson(success,n):
    z=1.959963984540054; p=success/n; d=1+z*z/n
    c=(p+z*z/(2*n))/d; e=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [c-e,c+e]

def finalize():
    dev=json.loads((ROOT/'results/dev_final/summary.json').read_text(encoding='utf-8'))
    test=json.loads((ROOT/'results/test_d0/summary.json').read_text(encoding='utf-8'))
    if (dev['expected'],dev['successful'],test['expected'],test['successful'])!=(50,50,200,200):
        raise ValueError('Final handoff requires all 50 development and 200 actual test predictions')
    frozen=json.loads((ROOT/'configs/frozen.json').read_text(encoding='utf-8'))
    pred=read_jsonl(ROOT/'results/test_d0/scored_predictions.jsonl')
    if len({r['question_id'] for r in pred})!=200 or any(r['config_id']!=frozen['config_id'] for r in pred):
        raise ValueError('Unexpected test identity/configuration')
    # Development configuration must have been frozen before the first new test response.
    freeze_time=datetime.datetime.fromisoformat(frozen['frozen_utc'])
    if any(datetime.datetime.fromisoformat(r['completed_utc'])<freeze_time for r in pred):
        raise ValueError('Test response predates development freeze')
    rng=random.Random(20261204)
    boot=sorted(sum(pred[rng.randrange(200)]['f1'] for _ in range(200))/200 for _ in range(2000))
    intervals={'em_wilson_95':wilson(sum(r['em'] for r in pred),200),
               'f1_question_bootstrap_95':[boot[49],boot[1949]],'bootstrap_replicates':2000,'seed':20261204}
    report={'status':'COMPLETE','date':'2026-12-04','scope':'Member 2: local d0 baseline only',
            'model':'Qwen3-4B Q4_K_M','config_id':frozen['config_id'],'development':dev,'test':test,
            'uncertainty':intervals,'test_tuning':False,'paid_cloud_api_calls':0}
    write_json(ROOT/'reports/member2_results.json',report)
    table=[]
    for label,summary in [('development_50',dev),('test_200',test)]+[(f'test_{k}',v) for k,v in test['by_type'].items()]:
        table.append({'split':label,'questions':summary['expected'],'successful':summary['successful'],
                      'EM_percent':100*summary['em'],'F1_percent':100*summary['f1'],
                      'mean_input_tokens':summary['mean_input_tokens_success'],
                      'mean_output_tokens':summary['mean_output_tokens_success'],
                      'mean_inference_seconds':summary['mean_latency_seconds_success']})
    with (ROOT/'reports/baseline_table.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    questions={r['question_id']:r['question'] for r in read_jsonl(ROOT/'data/model/study_test_d0.jsonl')}
    cases=[]
    for name,condition in [('exact_match',lambda r:r['em']==1),('partial_overlap',lambda r:r['em']==0 and r['f1']>0),
                           ('zero_overlap',lambda r:r['f1']==0)]:
        for row in [r for r in pred if condition(r)][:3]:
            cases.append({'category':name,'question_id':row['question_id'],'question':questions[row['question_id']],
                          'model_answer':row['answer_text'],'reference':row['reference_answer'],
                          'em':row['em'],'f1':row['f1'],
                          'note':'Metric-based selection only; semantic causes require reading the passages.'})
    write_json(ROOT/'reports/example_cases.json',cases)
    pilot={}
    for name in ['dev_smoke','dev_prompt_v2']:
        d=ROOT/'results'/name
        pilot[name]={'summary':json.loads((d/'summary.json').read_text(encoding='utf-8')),
                      'system_prompt':json.loads((d/'run_manifest.json').read_text(encoding='utf-8'))['system_prompt']}
    write_json(ROOT/'reports/development_decisions.json',{
        'selection':'Original short-answer prompt retained after two development-only pilots on the same first 10 questions.',
        'selection_criterion':'Higher pilot EM and F1, followed by full 50-question development validation.',
        'pilot_subset_size':10,'pilots':pilot,'additional_development_requests_due_to_v2':10,
        'test_set_used_for_selection':False,'scope_note':'Exploratory small-sample choice, not a claim of globally optimal prompting.'})
    docs=ROOT/'docs'; docs.mkdir(exist_ok=True)
    em=100*test['em']; f1=100*test['f1']
    methods=(
      '# Member 2: baseline methods and measured results\n\n'
      'We used Qwen3-4B quantized as Q4_K_M, running locally with llama.cpp b12973 on CPU '
      '(4 generation/batch threads, one request at a time). The model was not trained or fine-tuned. '
      'Weights were pinned to revision bc640142c66e1fdd12af0bd68f40445458f3869b and verified by SHA-256. '
      'We disabled thinking and context shifting, used an 8192-token context window, a 128-token output limit, '
      'temperature 0 and seed 20261204. The full sampling configuration, prompt and executable hash were frozen '
      'after development and before test inference. Greedy decoding was an experimental consistency choice, '
      'not a claim that these are the model vendor\'s recommended quality-optimal settings.\n\n'
      'The data consisted of 50 study-development and 200 study-test questions constructed by Member 1 '
      'from the public HotpotQA distractor development split. These are project partitions, not the official '
      'HotpotQA test set. All selected questions carry the source difficulty label hard. '
      'The d0 condition contained two complete annotated support documents, including '
      'their background sentences, and no additional non-support documents. The model saw only the question '
      'and neutral passage IDs, titles and full text; gold answers, support labels and experimental metadata '
      'were not included. The study-development set was used for prompt validation; a longer extractive prompt '
      'was tried on the same first 10 development questions and rejected in favor of the original short prompt. '
      'No test answers were used for configuration selection.\n\n'
      'Answer EM and token-overlap F1 follow the HotpotQA reference answer scorer: lowercasing, ASCII '
      'punctuation removal, article removal and whitespace normalization. We used the single original reference '
      'answer, without alias expansion or manual answer correction, and report answer metrics only. '
      'There were no missing or failed predictions in the final test set.\n\n'
      f'On 200 independent test questions, the measured d0 baseline achieved **{em:.2f}% EM** and '
      f'**{f1:.2f}% F1**. Average input/output usage was '
      f'{test["mean_input_tokens_success"]:.2f}/{test["mean_output_tokens_success"]:.2f} tokens per request. '
      f'Mean inference request latency was {test["mean_latency_seconds_success"]:.2f} seconds; model loading '
      'and prompt preflight are excluded. Token counts came from the local engine tokenizer, not estimates '
      'or a cloud bill.\n\n'
      'These results measure answer generation with annotated support already supplied, not end-to-end '
      'retrieval performance. Strict answer scoring can penalize semantically related aliases or extra words; '
      'this does not justify modifying the test references. Other limitations include quantization, a small '
      'model, a filtered public-data subset, possible imprecise source-question wording, '
      'only 19 comparison questions in the test set, single-run '
      'decoding and potential pretraining contamination. Later variants must reuse the same frozen setup.\n')
    (docs/'PAPER_MEMBER2.md').write_text(methods,encoding='utf-8')
    (docs/'RESULTS_成员2结果摘要.md').write_text(
      f'# 成员 2 已完成结果\n\n模型：Qwen3-4B Q4_K_M，本机 CPU，不重新训练。\n\n'
      f'- 开发集：50/50 成功；EM {dev["em"]*100:.2f}%，F1 {dev["f1"]*100:.2f}%。\n'
      f'- 正式 d0 测试：200/200 成功；EM {em:.2f}%，F1 {f1:.2f}%。\n'
      f'- 平均输入/输出 token：{test["mean_input_tokens_success"]:.2f}/{test["mean_output_tokens_success"]:.2f}。\n'
      f'- 平均推理请求耗时：{test["mean_latency_seconds_success"]:.2f} 秒，不含加载和预检。\n'
      f'- 本地推理，无收费云端 API 调用。\n\n'
      '成员 3 直接复用 results/test_d0 的逐题回答和配置；成员 4 使用同一模型程序处理排序/筛选后的输入；'
      '成员 5 可使用本目录英文方法稿及 reports/baseline_table.csv。数据来源与限制均需保留。\n',encoding='utf-8')
    (docs/'references_member2.bib').write_text('''@misc{qwen3technicalreport,
  title={Qwen3 Technical Report}, author={Qwen Team}, year={2025},
  eprint={2505.09388}, archivePrefix={arXiv}, url={https://arxiv.org/abs/2505.09388}}
@misc{llamacpp,
  title={llama.cpp}, author={{ggml-org contributors}}, year={2026},
  howpublished={Release b12973}, url={https://github.com/ggml-org/llama.cpp/releases/tag/b12973}}
''',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))

if __name__=='__main__': finalize()
