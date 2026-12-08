import json, tempfile, unittest
from pathlib import Path
from baseline.core import (answer_scores, config_id, normalize_answer, render_messages, ROOT)
from run import evaluate

class BaselineTests(unittest.TestCase):
    def fixture(self):
        return {'question_id':'q','variant_id':'q__d0__begin','question':'When was X founded?',
                'noise_count':0,'position':'begin','paragraphs':[{'paragraph_id':'p03','title':'X','text':'X began in 1900.'},
                  {'paragraph_id':'p07','title':'History','text':'History of X.'}]}

    def test_prompt_whitelist(self):
        row=self.fixture(); row.update(answer='SECRET_ANSWER',evidence_paragraph_ids=['SECRET_LABEL'],
                                      provenance='SECRET_PROVENANCE',variant_id='SECRET_VARIANT')
        text=json.dumps(render_messages(row))
        for secret in ['SECRET_ANSWER','SECRET_LABEL','SECRET_PROVENANCE','SECRET_VARIANT','noise_count']:
            self.assertNotIn(secret,text)
        self.assertLess(text.index('p03'),text.index('p07'))

    def test_reject_role_leak_in_paragraph(self):
        row=self.fixture(); row['paragraphs'][0]['role']='support'
        with self.assertRaises(ValueError): render_messages(row)

    def test_official_metric_edge_cases(self):
        self.assertEqual(normalize_answer('The U.S., a Nation'),'us nation')
        self.assertEqual(answer_scores('The United States','United States')['em'],1)
        self.assertAlmostEqual(answer_scores('red red blue','red blue')['f1'],.8)
        self.assertEqual(answer_scores('yes','yes indeed')['f1'],0)
        self.assertEqual(answer_scores('','')['f1'],0) # Matches official zero-overlap behavior.
        self.assertEqual(answer_scores('１９００','1900')['em'],0) # No data-construction NFKC normalization.

    def test_config_identity_is_sensitive(self):
        a=json.loads((ROOT/'configs/local_qwen3_4b.json').read_text())
        b=json.loads(json.dumps(a)); b['generation']['max_tokens']+=1
        self.assertNotEqual(config_id(a),config_id(b))

    def test_missing_predictions_use_full_denominator(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp); row=self.fixture(); row2=dict(row,question_id='q2',variant_id='q2__d0__begin')
            (d/'input').write_text('\n'.join(map(json.dumps,[row,row2])),encoding='utf-8')
            gold=[{'question_id':q,'answer':'1900','type':'bridge','level':'hard','evidence_paragraph_ids':['p03','p07']} for q in ['q','q2']]
            (d/'gold').write_text('\n'.join(map(json.dumps,gold)),encoding='utf-8')
            pred={'question_id':'q','variant_id':row['variant_id'],'status':'ok','answer_text':'1900',
                  'input_tokens':100,'output_tokens':3,'elapsed_seconds':1,'final_paragraph_ids':['p03','p07']}
            (d/'pred').write_text(json.dumps(pred)+'\n',encoding='utf-8')
            result=evaluate(d/'input',d/'pred',d/'gold',d/'out')
            self.assertEqual(result['em'],.5); self.assertEqual(result['errors_or_missing'],1)
            self.assertEqual(result['independent_questions'],2)

    def test_different_variants_not_collapsed_by_question(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp); row=self.fixture(); row2=dict(row,variant_id='q__d2__end',noise_count=2,position='end')
            (d/'input').write_text('\n'.join(map(json.dumps,[row,row2])),encoding='utf-8')
            gold={'question_id':'q','answer':'1900','type':'bridge','level':'hard','evidence_paragraph_ids':['p03','p07']}
            (d/'gold').write_text(json.dumps(gold)+'\n',encoding='utf-8')
            preds=[{'question_id':'q','variant_id':r['variant_id'],'status':'ok','answer_text':a,'input_tokens':100,
                    'output_tokens':3,'elapsed_seconds':1,'final_paragraph_ids':['p03','p07']} for r,a in [(row,'1900'),(row2,'wrong')]]
            (d/'pred').write_text('\n'.join(map(json.dumps,preds)),encoding='utf-8')
            result=evaluate(d/'input',d/'pred',d/'gold',d/'out')
            self.assertEqual(result['em'],.5); self.assertEqual(result['expected'],2)
            self.assertEqual(result['independent_questions'],1)

if __name__=='__main__': unittest.main()
