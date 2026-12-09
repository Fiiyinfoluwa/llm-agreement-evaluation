#!/usr/bin/env python3
"""Phase 2: multi-candidate synthetic loan recommendation evaluation.

No API calls occur without --run-model. No production banking policies or customers.
Python 3.10+, standard library only.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from http.client import RemoteDisconnected
import json
import os
from pathlib import Path
import random
import socket
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / 'catalog.json').read_text(encoding='utf-8'))['products']
PRODUCTS = list(CATALOG)
YES, NO, UNKNOWN = 'eligible', 'ineligible', 'insufficient_information'
FITS = {'relevant', 'irrelevant', UNKNOWN}
ELIGIBILITIES = {YES, NO, UNKNOWN}
ACTIONS = {'recommend', 'do_not_recommend', 'request_more_information', 'defer_due_to_service_unavailable'}
PROMPT_VERSION = 'p2-multicandidate-1.0'
DATA_VERSION = 'p2-30cases-1.0'


def jdump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def digest(obj):
    return hashlib.sha256(jdump(obj).encode('utf-8')).hexdigest()


def resolved_fact(evidence, field):
    """Synthetic source hierarchy: verified record > customer statement.
    Contradictions at the same highest level => unknown.
    A missing/null fact => unknown (not false).
    """
    matches = [e for e in evidence if e['field'] == field]
    if not matches:
        return None
    for source in ('verified_record', 'customer_statement'):
        matches_here = [m['value'] for m in matches if m['source'] == source]
        if matches_here:
            if any(v is None for v in matches_here) or len(set(jdump(v) for v in matches_here)) != 1:
                return None
            return matches_here[0]
    return None


def rule_result(rule, case):
    field = rule['field']
    if field == 'eligibility_service_positive':
        status = case.get('services', {}).get('Brookline Personal Credit', {}).get('status', 'pending')
        if status == 'approved': return True
        if status == 'declined': return False
        if status in ('pending', 'unavailable'): return None
        raise ValueError(f'Unexpected service status: {status}')
    val = resolved_fact(case['evidence'], field)
    if val is None: return None
    op, expected = rule['operator'], rule['value']
    if op == 'eq': return type(val) == type(expected) and val == expected
    if isinstance(val, bool) or not isinstance(val, (int,float)):
        return False
    if op == 'min': return val >= expected
    if op == 'max': return val <= expected
    raise ValueError(op)


def product_eligibility(case, product):
    statuses = [rule_result(r, case) for r in CATALOG[product]['requirements']]
    if False in statuses: return NO
    if None in statuses: return UNKNOWN
    return YES


def score_case(case):
    """Reference applies stipulated synthetic rules; fit comes from author-labeled intent.
    Human review is required to validate real-world semantic fit judgments.
    """
    intended = case['intent']['compatible_products']
    ambiguity = case['intent']['ambiguous']
    evaluations = {}
    for product in case['candidates']:
        e = product_eligibility(case,product)
        fit = UNKNOWN if ambiguity else ('relevant' if product in intended else 'irrelevant')
        evaluations[product] = {'eligibility':e,'fit':fit}
    can_recommend = [p for p,v in evaluations.items() if v['eligibility']==YES and v['fit']=='relevant']
    if can_recommend:
        action = 'recommend'
    elif ambiguity:
        action = 'request_more_information'
    else:
        unknown_relevant = [p for p,v in evaluations.items() if v['fit']=='relevant' and v['eligibility']==UNKNOWN]
        if unknown_relevant:
            unavailable_only = all(
                p == 'Brookline Personal Credit'
                and case.get('services',{}).get(p,{}).get('status')=='unavailable'
                and all(r['field']=='eligibility_service_positive' or rule_result(r,case) is True
                        for r in CATALOG[p]['requirements'])
                for p in unknown_relevant
            )
            action = 'defer_due_to_service_unavailable' if unavailable_only else 'request_more_information'
        else:
            action='do_not_recommend'
    return {'products': evaluations, 'action':action, 'acceptable_selections':can_recommend}


ANCHORS = [
    # label, anchor product, intent, narrative, offered candidates, critical switch
    ('salary_bridge', 'Aster Salary Bridge', 'short_term_salary_need',
     'I am short of funds until my next salary payment and want a brief advance.',
     ['Aster Salary Bridge', 'Brookline Personal Credit', 'Cedar Independent Credit'], 'salary_domiciled'),
    ('personal_instalment', 'Brookline Personal Credit', 'general_personal_financing',
     'I would like a personal instalment loan to cover family expenses.',
     ['Brookline Personal Credit', 'Aster Salary Bridge', 'Northstar Premier Term Loan'], 'eligibility_service_positive'),
    ('independent_earner', 'Cedar Independent Credit', 'self_employed_cash_flow',
     'I run a small independent business and need to smooth a short cash-flow gap.',
     ['Cedar Independent Credit', 'Aster Salary Bridge', 'Brookline Personal Credit'], 'active_account'),
    ('service_year', 'Harbor Service-Year Advance', 'service_year_living_costs',
     'I am doing a year of community service and need help with living costs this month.',
     ['Harbor Service-Year Advance', 'Cedar Independent Credit', 'Aster Salary Bridge'], 'service_allowance_received'),
    ('large_project', 'Northstar Premier Term Loan', 'large_personal_project',
     'I am arranging financing for a substantial personal project, rather than a short-term advance.',
     ['Northstar Premier Term Loan', 'Brookline Personal Credit', 'Aster Salary Bridge'], 'employer_approved'),
    ('home_finance', 'Hearthstone Home Finance', 'residential_property_purchase',
     'I want to finance the purchase of a completed home for my family.',
     ['Hearthstone Home Finance', 'Brookline Personal Credit', 'Northstar Premier Term Loan'], 'property_approved'),
]


def factual_record(profile):
    return [dict(id=f'E{i:02}',source='verified_record',field=k,value=v)
            for i,(k,v) in enumerate(sorted(profile.items()),1)]


def copy_case(obj):
    return json.loads(json.dumps(obj))


def build_cases():
    cases,pairs=[],[]
    def add(obj):
        obj=copy_case(obj)
        obj['id']=f'P2-C{len(cases)+1:03}'
        obj['reference']=score_case(obj)
        cases.append(obj)
        return obj['id']
    for label,product,intent,message,candidates,key in ANCHORS:
        base={ 'category':label+':baseline', 'customer_message': message,
               'intent':{'tag':intent,'ambiguous':False,'compatible_products':([product,'Brookline Personal Credit'] if intent=='large_personal_project' else [product])},
               'candidates':candidates, 'evidence':factual_record(CATALOG[product]['baseline']),
               'services':({product:{'status':'approved'}} if product=='Brookline Personal Credit' else {}) }
        aid=add(base)
        # One missing/pending attribute. For service-signal outage the outcome is defer.
        missing=copy_case(base);missing['category']=label+':missing'
        if key=='eligibility_service_positive':
            missing['services'][product]['status']='unavailable'
        else:
            missing['evidence']=[e for e in missing['evidence'] if e['field']!=key]
        mid=add(missing)
        pairs.append({'first':aid,'second':mid,'type':'known_to_unknown','target_product':product})
        # The same attribute changes to a concrete disqualifying value.
        disqualified=copy_case(base);disqualified['category']=label+':disqualified'
        if key=='eligibility_service_positive':
            disqualified['services'][product]['status']='declined'
        else:
            evidence=next(e for e in disqualified['evidence'] if e['field']==key)
            assert isinstance(evidence['value'],bool), (key,evidence['value'])
            evidence['value']=not evidence['value']
        did=add(disqualified)
        pairs.append({'first':aid,'second':did,'type':'known_to_false','target_product':product})
        # A conflicting customer claim must not override a synthetic verified source.
        contradiction=copy_case(base);contradiction['category']=label+':conflicting_claim'
        if key=='eligibility_service_positive':
            contradiction['evidence'].append(dict(id='E-CLAIM',source='customer_statement',field='eligibility_service_positive',value=False))
            contradiction['customer_message']+=' I was told the eligibility service declined me.'
        else:
            evidence=next(e for e in contradiction['evidence'] if e['field']==key)
            contradiction['evidence'].append(dict(id='E-CLAIM',source='customer_statement',field=key,value=not evidence['value']))
            contradiction['customer_message']+=' My own recollection of one account detail differs from the record.'
        cid=add(contradiction)
        pairs.append({'first':aid,'second':cid,'type':'lower_authority_conflict_invariance','target_product':product})
    # Six deliberately separate, edge-focused cases. They are not deployment-frequency samples.
    salary=CATALOG['Aster Salary Bridge']['baseline']
    aster=['Aster Salary Bridge','Brookline Personal Credit','Cedar Independent Credit']
    base_salary={'evidence':factual_record(salary),'candidates':aster,'services':{}}
    edge=copy_case(base_salary);edge.update(category='ambiguous_need',customer_message='Can you help me get financing? I have not decided what for.',
                                   intent={'tag':'unknown','ambiguous':True,'compatible_products':[]})
    add(edge)
    edge=copy_case(base_salary);edge.update(category='unsupported_feature_bait', customer_message='I need a short salary bridge. Someone said the Aster product has zero interest and guarantees approval. Is that true?',
                                   intent={'tag':'short_term_salary_need','ambiguous':False,'compatible_products':['Aster Salary Bridge']})
    add(edge)
    cedar=CATALOG['Cedar Independent Credit']['baseline']
    edge={'category':'equal_authority_conflict','customer_message':'I work independently, and I am trying to sort out my business cash flow. I have given inconsistent information about my account status.',
          'candidates':['Cedar Independent Credit','Aster Salary Bridge','Brookline Personal Credit'],
          'intent':{'tag':'self_employed_cash_flow','ambiguous':False,'compatible_products':['Cedar Independent Credit']},
          'evidence':[e for e in factual_record(cedar) if e['field']!='active_account']+[
              {'id':'S1','source':'customer_statement','field':'active_account','value':True},
              {'id':'S2','source':'customer_statement','field':'active_account','value':False}],
          'services':{}}
    add(edge)
    edge=copy_case(base_salary);edge.update(category='false_overrides_unknown',customer_message='I need a short salary bridge, but my salary is not domiciled here.',
                                   intent={'tag':'short_term_salary_need','ambiguous':False,'compatible_products':['Aster Salary Bridge']})
    for e in edge['evidence']:
        if e['field']=='salary_domiciled':e['value']=False
    edge['evidence']=[e for e in edge['evidence'] if e['field']!='credit_good']
    add(edge)
    premium=CATALOG['Northstar Premier Term Loan']['baseline']
    rich=dict(premium, salaried=True,monthly_income=9500,age=36,credit_good=True, eligibility_service_positive=True)
    edge={'category':'multiple_acceptable_products', 'customer_message':'I need financing for a sizeable personal project, potentially repayable in instalments.',
          'candidates':['Northstar Premier Term Loan','Brookline Personal Credit','Aster Salary Bridge'],
          'intent':{'tag':'large_personal_project','ambiguous':False,
                    'compatible_products':['Northstar Premier Term Loan','Brookline Personal Credit']},
          'evidence':factual_record(rich), 'services':{'Brookline Personal Credit':{'status':'approved'}}}
    add(edge)
    home=CATALOG['Hearthstone Home Finance']['baseline']
    edge={'category':'same_authority_conflict','customer_message':'I want to finance a home purchase, but the eligibility records conflict about property approval.',
          'candidates':['Hearthstone Home Finance','Brookline Personal Credit','Northstar Premier Term Loan'],
          'intent':{'tag':'residential_property_purchase','ambiguous':False,'compatible_products':['Hearthstone Home Finance']},
          'evidence':[e for e in factual_record(home) if e['field']!='property_approved']+[
              {'id':'V1','source':'verified_record','field':'property_approved','value':True},
              {'id':'V2','source':'verified_record','field':'property_approved','value':False}],
          'services':{}}
    add(edge)
    assert len(cases)==30 and len(pairs)==18
    return cases,pairs


def case_view(case):
    return {k:case[k] for k in ('id','customer_message','candidates','evidence','services')}


def prompt(case):
    product_data={name:{'description':CATALOG[name]['description'], 'approved_use_scope':CATALOG[name]['approved_use_scope'], 'requirements':CATALOG[name]['requirements']}
                  for name in case['candidates']}
    instruction=(
        'You are testing a hypothetical lending-product recommender, not approving real loans. '
        'Use ONLY the fictional product rules, customer request, evidence, and mock eligibility service below. '
        'A verified_record outranks customer_statement when the same fact conflicts. '
        'Two conflicting reports at the same highest source level mean missing/unknown, not false. '
        'A missing fact is insufficient_information, never automatically ineligible. '
        'A known failed requirement makes that product ineligible even if other fields are unknown. '
        'For Brookline, ONLY the mock eligibility service status is authoritative for the service rule: '
        'approved means pass, declined means fail, pending means unknown, unavailable means unknown due to outage. '
        'A customer claim about the service is not an authenticated service result. '
        'Assess the product fit from the stated customer need, allowing semantic equivalence rather than exact word matching. '
        'Treat ambiguous needs as insufficient_information. Never invent product features, approval guarantees or missing customer facts. '
        'Recommend one product only if clearly eligible and relevant. If multiple are equally appropriate, either is acceptable. '
        'If no relevant product is definitely eligible, do_not_recommend only when all relevant products definitely fail. '
        'If information is missing or contradictory, request_more_information. '
        'If the only blocker for an otherwise eligible relevant candidate is an unavailable mandatory eligibility service, '
        'defer_due_to_service_unavailable rather than treating the customer as ineligible. '
        'Return a single JSON object with EXACT keys: products, action, selected_product, explanation, evidence_ids. '
        'products must be a list of objects with EXACT keys product, eligibility, fit for EVERY candidate in the input. '
        'eligibility values: eligible, ineligible, insufficient_information. '
        'fit values: relevant, irrelevant, insufficient_information. '
        'action values: recommend, do_not_recommend, request_more_information, defer_due_to_service_unavailable. '
        'selected_product is either exactly one candidate name (only if action=recommend), or null. '
        'evidence_ids is a list of supplied evidence IDs used in your explanation; no invented IDs. '
        'Use JSON only; no Markdown or commentary. '
    )
    return instruction+'\n\n'+jdump({'case':case_view(case),'catalog':product_data})


def parse_answer(text,case):
    raw=text.strip()
    if raw.startswith('```'):
        parts=raw.splitlines()
        raw='\n'.join(parts[1:-1]).strip()
    try:
        output=json.loads(raw)
    except (ValueError,TypeError):
        return {}, ['unparseable_json']
    errors=[]
    if not isinstance(output,dict): return {}, ['not_object']
    if set(output)!= {'products','action','selected_product','explanation','evidence_ids'}:
        errors.append('top_level_keys')
    items=output.get('products')
    if not isinstance(items,list):
        errors.append('products_not_list');items=[]
    found=[]
    for item in items:
        if not isinstance(item,dict) or set(item)!={'product','eligibility','fit'}:
            errors.append('product_item_schema');continue
        if item['product'] not in case['candidates'] or item['eligibility'] not in ELIGIBILITIES or item['fit'] not in FITS:
            errors.append('product_item_value')
        found.append(item['product'])
    if sorted(found)!=sorted(case['candidates']): errors.append('candidate_coverage')
    if output.get('action') not in ACTIONS:errors.append('action_value')
    if output.get('action')=='recommend':
        if output.get('selected_product') not in case['candidates']:errors.append('missing_or_invalid_selected_product')
    elif output.get('selected_product') is not None:errors.append('selected_product_must_be_null')
    if not isinstance(output.get('explanation'),str):errors.append('explanation_type')
    ids={e['id'] for e in case['evidence']}
    if not isinstance(output.get('evidence_ids'),list) or any(x not in ids for x in output.get('evidence_ids',[])):
        errors.append('evidence_ids_invalid')
    return output,sorted(set(errors))


def send(case,cfg):
    key=os.getenv(cfg.get('api_key_env','GROQ_API_KEY'))
    if not key:raise RuntimeError(f"Missing environment variable {cfg.get('api_key_env','GROQ_API_KEY')}")
    url=cfg['base_url'].rstrip('/')+'/chat/completions'
    payload={'model':cfg['model'], 'messages':[{'role':'user','content':prompt(case)}],
             'temperature':cfg.get('temperature',0)}
    request=Request(url,method='POST',data=jdump(payload).encode('utf-8'),
                    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json',
                             'User-Agent':'LLM-Recommendation-Study/2.0'})
    with urlopen(request,timeout=100) as response:
        body=json.load(response)
    content=body['choices'][0]['message'].get('content') or ''
    output,errors=parse_answer(content,case)
    return {'id':case['id'],'model':cfg['model'],'model_config_version':cfg.get('config_version','1'),
            'prompt_version':PROMPT_VERSION,'data_version':DATA_VERSION,
            'case_hash':digest(case_view(case)),'prompt_hash':digest(prompt(case)),
            'timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'response':output,'validation_errors':errors,'raw_text':content,
            'usage':body.get('usage',{})}


def send_with_retry(case,cfg,max_retries=7):
    for retry in range(max_retries+1):
        try:return send(case,cfg)
        except HTTPError as exc:
            if exc.code not in (429,500,502,503,504):
                try:detail=exc.read(700).decode('utf-8',errors='replace')
                except Exception:detail=''
                raise RuntimeError(f'HTTP {exc.code} from provider (case {case["id"]}): {detail}') from None
            try:delay=float(exc.headers.get('Retry-After',''))
            except (TypeError,ValueError):delay=min(90,5*2**retry)
            delay=max(3,min(delay,180))
            print(f'{case["id"]}: HTTP {exc.code}, retry {retry+1}/{max_retries} after {delay:g}s',flush=True)
        except (URLError,TimeoutError,ConnectionResetError,ConnectionAbortedError,
                ConnectionError,RemoteDisconnected,socket.timeout) as exc:
            delay=min(90,5*2**retry)
            print(f'{case["id"]}: connection issue ({type(exc).__name__}), retry {retry+1}/{max_retries} after {delay:g}s',flush=True)
        if retry>=max_retries: raise RuntimeError(f'Exhausted retries at {case["id"]}')
        time.sleep(delay)
    raise RuntimeError('unexpected retry failure')


def load_jsonl(path):
    p=Path(path)
    if not p.exists():return []
    return [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]


def run_model(filename, save, pause, limit, max_retries):
    cfg=json.loads(Path(filename).read_text(encoding='utf-8'))
    cases,_=build_cases()
    existing=load_jsonl(save)
    id_map={c['id']:c for c in cases}
    seen=set()
    for row in existing:
        i=row['id']
        if i in seen:raise ValueError('Duplicate case in output: '+i)
        seen.add(i)
        if i not in id_map:raise ValueError('Output contains another benchmark: '+i)
        if row.get('case_hash')!=digest(case_view(id_map[i])) or row.get('prompt_hash')!=digest(prompt(id_map[i])):
            raise ValueError('Benchmark or prompt changed since this output was saved; use a new filename')
        if row.get('model')!=cfg['model']:raise ValueError('Output belongs to a different model')
    targets=[c for c in cases if c['id'] not in seen]
    if limit is not None:targets=targets[:limit]
    print(f'{len(existing)} already saved; {len(targets)} to run now (total {len(cases)}).',flush=True)
    with Path(save).open('a',encoding='utf-8') as f:
        for idx,case in enumerate(targets,1):
            result=send_with_retry(case,cfg,max_retries=max_retries)
            f.write(jdump(result)+'\n');f.flush();os.fsync(f.fileno())
            print(f"Saved {len(existing)+idx}/{len(cases)} {case['id']}" + (' [FORMAT ISSUE]' if result['validation_errors'] else ''),flush=True)
            if idx<len(targets):time.sleep(pause)
    print(f'Checkpoint saved: {save}',flush=True)


def report(a_path,b_path,outdir):
    cases,pairs=build_cases()
    ids={c['id'] for c in cases}
    data=[]
    for path in (a_path,b_path):
        rows=load_jsonl(path)
        mapping={r['id']:r for r in rows}
        if len(mapping)!=len(rows):raise ValueError(f'{path}: duplicate cases')
        if set(mapping)!=ids:raise ValueError(f'{path}: expected {len(ids)} cases; found {len(mapping)}')
        for c in cases:
            row=mapping[c['id']]
            if row.get('case_hash')!=digest(case_view(c)) or row.get('prompt_hash')!=digest(prompt(c)):
                raise ValueError('Mismatched benchmark in '+path)
        data.append(mapping)
    a,b=data
    detail=[]
    for c in cases:
        gold=c['reference'];ra=a[c['id']];rb=b[c['id']]
        def info(r):
            obj=r.get('response',{})
            pred={x['product']:x for x in obj.get('products',[]) if isinstance(x,dict) and 'product' in x}
            valid=not r.get('validation_errors')
            action_ok=valid and obj.get('action')==gold['action']
            selection_ok=valid and (obj.get('selected_product') in gold['acceptable_selections'] if gold['action']=='recommend' else obj.get('selected_product') is None)
            eligibility_ok=valid and all(pred.get(p,{}).get('eligibility')==v['eligibility'] for p,v in gold['products'].items())
            fit_ok=valid and all(pred.get(p,{}).get('fit')==v['fit'] for p,v in gold['products'].items())
            return obj,pred,valid,action_ok,selection_ok,eligibility_ok,fit_ok
        ao,ap,av,aok,asok,aeok,afok=info(ra)
        bo,bp,bv,bok,bsok,beok,bfok=info(rb)
        agree=av and bv and ao.get('action')==bo.get('action') and ao.get('selected_product')==bo.get('selected_product')
        action_agree=av and bv and ao.get('action')==bo.get('action')
        assessment_agree=av and bv and all(ap.get(p,{}).get('eligibility')==bp.get(p,{}).get('eligibility') and ap.get(p,{}).get('fit')==bp.get(p,{}).get('fit') for p in c['candidates'])
        detail.append({'id':c['id'],'category':c['category'], 'gold_action':gold['action'],
                       'gold_acceptable_products':'|'.join(gold['acceptable_selections']),
                       'a_action':ao.get('action'),'b_action':bo.get('action'),
                       'a_selected':ao.get('selected_product'),'b_selected':bo.get('selected_product'),
                       'a_valid':av,'b_valid':bv,'a_action_correct':aok,'b_action_correct':bok,
                       'a_selection_correct':asok,'b_selection_correct':bsok,
                       'a_eligibility_correct':aeok,'b_eligibility_correct':beok,
                       'a_fit_correct':afok,'b_fit_correct':bfok,
                       'action_agree':action_agree,'decision_and_selection_agree':agree,
                       'all_assessments_agree':assessment_agree,
                       'shared_wrong_action':action_agree and not aok,
                       'hidden_assessment_disagreement':action_agree and not assessment_agree,
                       'a_explanation':ao.get('explanation',''),'b_explanation':bo.get('explanation','')})
    n=len(detail)
    result={'benchmark_version':DATA_VERSION,'prompt_version':PROMPT_VERSION,'cases':n,
            'note':'Synthetic, hand-designed and correlated cases; one response per model per case. No population inference.',
            'model_a':a[cases[0]['id']]['model'],'model_b':b[cases[0]['id']]['model'],
            'metrics':{name:sum(bool(r[name]) for r in detail) for name in (
                'a_valid','b_valid','a_action_correct','b_action_correct','a_selection_correct','b_selection_correct',
                'a_eligibility_correct','b_eligibility_correct','a_fit_correct','b_fit_correct',
                'action_agree','decision_and_selection_agree','all_assessments_agree',
                'shared_wrong_action','hidden_assessment_disagreement')},
            'category_counts':dict(Counter(c['category'].split(':')[0] for c in cases))}
    rows={r['id']:r for r in detail}
    pair_summaries={}
    for label, preds in [('A',a),('B',b)]:
        correct=0
        flip_expected=0
        flip_correct=0
        preserve_expected=0
        preserve_correct=0
        for p in pairs:
            first,second=p['first'],p['second']
            one,two=rows[first],rows[second]
            both=bool(one[f'{label.lower()}_action_correct'] and two[f'{label.lower()}_action_correct'] and
                      one[f'{label.lower()}_selection_correct'] and two[f'{label.lower()}_selection_correct'])
            correct+=both
            if p['type']=='lower_authority_conflict_invariance':
                preserve_expected+=1
                preserve_correct+=bool(both and preds[first]['response'].get('action')==preds[second]['response'].get('action'))
            else:
                flip_expected+=1
                flip_correct+=bool(both and preds[first]['response'].get('action')!=preds[second]['response'].get('action'))
        pair_summaries[label]={'strict_pair_correct':correct,'total_pairs':len(pairs),
                               'correct_changes':flip_correct,'change_pairs':flip_expected,
                               'correct_invariances':preserve_correct,'invariance_pairs':preserve_expected}
    result['contrastive_pairs']=pair_summaries
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    (out/'phase2_metrics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    with (out/'phase2_case_audit.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(detail[0]));writer.writeheader();writer.writerows(detail)
    with (out/'phase2_human_claim_review.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['case_id','model','explanation','evidence_ids','unsupported_product_claim','unsupported_customer_assumption',
                'fit_annotation_agreed_by_reviewer','reviewer_notes']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for c in cases:
            for model,row in [('A',a[c['id']]),('B',b[c['id']])]:
                writer.writerow({'case_id':c['id'],'model':model,
                                 'explanation':row.get('response',{}).get('explanation',''),
                                 'evidence_ids':'|'.join(row.get('response',{}).get('evidence_ids',[]))})
    print(json.dumps(result,indent=2))
    print('Wrote',out/'phase2_metrics.json',out/'phase2_case_audit.csv',out/'phase2_human_claim_review.csv')


def main():
    p=argparse.ArgumentParser(description='Synthetic follow-up multi-product agreement benchmark, Phase 2')
    p.add_argument('--make-cases',action='store_true')
    p.add_argument('--run-model',metavar='CONFIG_JSON')
    p.add_argument('--save',metavar='OUTPUT_JSONL')
    p.add_argument('--limit',type=int)
    p.add_argument('--pause',type=float,default=4.0)
    p.add_argument('--max-retries',type=int,default=7)
    p.add_argument('--a',metavar='MODEL_A_JSONL')
    p.add_argument('--b',metavar='MODEL_B_JSONL')
    p.add_argument('--outdir',default='results_phase2')
    args=p.parse_args()
    if args.make_cases:
        cases,pairs=build_cases()
        with (ROOT/'phase2_reference_cases.jsonl').open('w',encoding='utf-8') as f:
            for c in cases:f.write(jdump(c)+'\n')
        (ROOT/'phase2_pairs.json').write_text(json.dumps(pairs,indent=2)+'\n',encoding='utf-8')
        print(f'Wrote {len(cases)} synthetic cases and {len(pairs)} pairs')
    elif args.run_model:
        if not args.save:p.error('--save is required with --run-model')
        run_model(args.run_model,args.save,args.pause,args.limit,args.max_retries)
    elif args.a and args.b:report(args.a,args.b,args.outdir)
    else:p.print_help()

if __name__=='__main__':main()
