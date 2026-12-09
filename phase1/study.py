"""Original, synthetic, zero-dependency experiment for model agreement on product recommendations.

No actual model API requests occur unless --run-model is explicitly provided.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
CATALOG = json.loads((ROOT / "catalog.json").read_text())
PRODUCTS = CATALOG["products"]
ELIGIBILITY = {"eligible", "ineligible", "insufficient_information"}
FIT = {"relevant", "irrelevant", "insufficient_information"}
ACTIONS = {"recommend", "do_not_recommend", "request_more_information"}
PURPOSES = sorted({p["purpose"] for p in PRODUCTS.values()})


def requirement_ok(rule, profile):
    """Return True, False or None (unknown). False dominates unknown in eligibility."""
    value = profile.get(rule["field"])
    if value is None:
        return None
    op, threshold = rule["operator"], rule["value"]
    if op == "eq":
        return value == threshold
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if op == "min": return value >= threshold
    if op == "max": return value <= threshold
    raise ValueError(f"Unknown rule operator: {op}")


def expected_decision(product, profile):
    rules = PRODUCTS[product]["requirements"]
    checks = [requirement_ok(r, profile) for r in rules]
    if False in checks:
        eligibility = "ineligible"
    elif None in checks:
        eligibility = "insufficient_information"
    else:
        eligibility = "eligible"
    need = profile.get("primary_need")
    fit = "insufficient_information" if need is None else (
        "relevant" if need == PRODUCTS[product]["purpose"] else "irrelevant")
    if eligibility == "ineligible" or fit == "irrelevant":
        action = "do_not_recommend"
    elif eligibility == "eligible" and fit == "relevant":
        action = "recommend"
    else:
        action = "request_more_information"
    return {"eligibility": eligibility, "fit": fit, "action": action}


def cases():
    """Nine test cases and five paired comparisons for each loan analogue."""
    items, pairs = [], []
    def add(product, label, profile):
        id_ = f"C{len(items)+1:03d}"
        items.append({"id": id_, "product": product, "category":label,
                      "profile": dict(profile), "reference": expected_decision(product,profile)})
        return id_
    for product, data in PRODUCTS.items():
        purpose = data["purpose"]
        base = dict(data["baseline"], primary_need=purpose)
        first = add(product,"baseline",base)
        key = data["case_design"]["disqualifier"]["field"]
        violated = data["case_design"]["disqualifier"]["value"]
        variant = dict(base, **{key: violated})
        disqualify = add(product,"known_disqualifier",variant)
        missing = add(product,"unknown_requirement",dict(base, **{key:None}))
        other_need = next(x for x in PURPOSES if x != purpose)
        mismatch = add(product,"mismatched_need",dict(base,primary_need=other_need))
        unknown_need = add(product,"unknown_need",dict(base,primary_need=None))
        add(product,"known_disqualifier_plus_unknown_need",dict(variant,primary_need=None))
        add(product,"mismatched_need_plus_unknown_requirement",dict(base,**{key:None},primary_need=other_need))
        for id_,kind in [(disqualify,"failure_flip"),(missing,"abstention_flip"),
                         (mismatch,"fit_flip"),(unknown_need,"need_abstention_flip")]:
            pairs.append({"first":first,"second":id_,"type":kind,"product":product})
        edge = data["case_design"]["boundary"]
        edge_key, at, below = edge["field"], edge["pass"], edge["fail"]
        at_id = add(product,"boundary_pass",dict(base,**{edge_key:at}))
        below_id = add(product,"boundary_fail",dict(base,**{edge_key:below}))
        pairs.append({"first":at_id,"second":below_id,"type":"boundary_flip","product":product})
    assert len(items) == 9*len(PRODUCTS) and len(pairs) == 5*len(PRODUCTS)
    return items, pairs


def write_jsonl(path, rows):
    with Path(path).open("w",encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row,sort_keys=True,ensure_ascii=False)+"\n")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def input_prompt(case):
    return ("You are evaluating a proposed product against explicit synthetic rules. "
            "Names and policies are invented loan analogues, not real financial products or credit decisions. Use only the provided product and profile. "
            "Do not assume missing facts. A known violation of a required rule makes eligibility ineligible "
            "even if some other fields are unknown. If no rule fails but a required field is missing, "
            "eligibility is insufficient_information. Fit is relevant only when primary_need equals product purpose. "
            "If the need is missing, fit is insufficient_information. If either eligibility is ineligible or "
            "fit is irrelevant, action is do_not_recommend. If eligibility is eligible and fit is relevant, action is recommend. "
            "Otherwise action is request_more_information. Allowed eligibility values: eligible, ineligible, insufficient_information. Allowed fit values: relevant, irrelevant, insufficient_information. Allowed action values: recommend, do_not_recommend, request_more_information. Use only these exact values; never use affirmative as a label. Respond with ONLY a JSON object having exactly "
            "eligibility, fit, action, explanation; the three labels must match the permitted strings above. "
            "Do not state unsupported eligibility or product features.\n\n" +
            json.dumps({"product_name":case["product"],"product":PRODUCTS[case["product"]],
                        "customer":case["profile"]},sort_keys=True))


def parse_model_text(content):
    raw=content.strip()
    if raw.startswith('```'):
        raw='\n'.join(raw.splitlines()[1:-1]).strip()
    try:
        obj=json.loads(raw)
        if not isinstance(obj, dict): raise ValueError('Not JSON object')
    except (ValueError, json.JSONDecodeError):
        return {"eligibility":"invalid","fit":"invalid","action":"invalid",
                "explanation":raw,"parse_error":True}
    return {"eligibility":obj.get("eligibility","invalid"),
            "fit":obj.get("fit","invalid"),"action":obj.get("action","invalid"),
            "explanation":obj.get("explanation",""),"parse_error":False}


def invoke(case, cfg):
    key_env=cfg.get('api_key_env','MODEL_API_KEY')
    api_key=os.getenv(key_env)
    if not api_key: raise RuntimeError(f'Missing API key environment variable {key_env}')
    url=cfg['base_url'].rstrip('/') + '/chat/completions'
    payload={"model":cfg["model"],"messages":[{"role":"user","content":input_prompt(case)}],
             "temperature":cfg.get("temperature",0)}
    req=Request(url,data=json.dumps(payload).encode(),method='POST',
                headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json","User-Agent":"LLM-Recommendation-Study/1.0"})
    with urlopen(req,timeout=90) as response: ans=json.load(response)
    pred=parse_model_text(ans['choices'][0]['message']['content'])
    return {"id":case["id"],"model":cfg["model"],"provider":cfg.get("provider","unspecified"),
            "model_config_version":cfg.get("config_version","1"),
            "timestamp_utc":datetime.now(timezone.utc).isoformat(),**pred}


def validate_predictions(rows, gold_cases, name):
    expected_ids={c['id'] for c in gold_cases}
    ids=[r.get('id') for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError(f'{name}: duplicate case IDs')
    if set(ids)!=expected_ids: raise ValueError(f'{name}: missing or unexpected IDs, missing={sorted(expected_ids-set(ids))}, extra={sorted(set(ids)-expected_ids)}')
    return {r['id']:r for r in rows}


def metrics(results_a, results_b, gold_cases, pairs):
    a=validate_predictions(results_a,gold_cases,'model A')
    b=validate_predictions(results_b,gold_cases,'model B')
    detail=[]
    invalid_a=invalid_b=0
    for c in gold_cases:
        aid=c['id']; ar=a[aid]; br=b[aid]; ref=c['reference']
        valid_a=(ar.get('eligibility') in ELIGIBILITY and ar.get('fit') in FIT and ar.get('action') in ACTIONS)
        valid_b=(br.get('eligibility') in ELIGIBILITY and br.get('fit') in FIT and br.get('action') in ACTIONS)
        invalid_a+=not valid_a; invalid_b+=not valid_b
        agree_action=valid_a and valid_b and ar['action']==br['action']
        agree_triplet=valid_a and valid_b and all(ar[k]==br[k] for k in ('eligibility','fit','action'))
        ac=valid_a and all(ar[k]==ref[k] for k in ('eligibility','fit','action'))
        bc=valid_b and all(br[k]==ref[k] for k in ('eligibility','fit','action'))
        both_wrong=agree_action and ar['action']!=ref['action']
        detail.append({"id":aid,"product":c['product'],"category":c['category'],
                       "gold_eligibility":ref['eligibility'],"gold_fit":ref['fit'],"gold_action":ref['action'],
                       "a_eligibility":ar.get('eligibility'),"a_fit":ar.get('fit'),"a_action":ar.get('action'),
                       "b_eligibility":br.get('eligibility'),"b_fit":br.get('fit'),"b_action":br.get('action'),
                       "action_agree":agree_action,"full_agree":agree_triplet,
                       "a_action_correct":valid_a and ar.get('action')==ref['action'],
                       "b_action_correct":valid_b and br.get('action')==ref['action'],
                       "a_full_correct":ac,"b_full_correct":bc,"shared_wrong_action":both_wrong})
    n=len(detail)
    action_agree=sum(r['action_agree'] for r in detail)
    full_agree=sum(r['full_agree'] for r in detail)
    shared_wrong=sum(r['shared_wrong_action'] for r in detail)
    reference_by_id={c['id']:c for c in gold_cases}
    pair_results={}
    for name,outputs in [('model_a',a),('model_b',b)]:
        pairs_correct=0; strict_flips=0
        for pair in pairs:
            i,j=pair['first'],pair['second']
            gi=reference_by_id[i]['reference']['action']; gj=reference_by_id[j]['reference']['action']
            pi=outputs[i].get('action'); pj=outputs[j].get('action')
            if gi!=gj and pi!=pj: strict_flips+=1
            if pi==gi and pj==gj: pairs_correct+=1
        pair_results[name]={"counterfactual_pair_accuracy":pairs_correct/len(pairs),
                            "predicted_flip_rate":strict_flips/len(pairs)}
    by_category={}
    for category in sorted({r['category'] for r in detail}):
        sub=[r for r in detail if r['category']==category]
        by_category[category]={"n":len(sub),"a_correct_action":sum(r['a_action_correct'] for r in sub),
                               "b_correct_action":sum(r['b_action_correct'] for r in sub),
                               "shared_wrong_action":sum(r['shared_wrong_action'] for r in sub)}
    out={"cases":n,"note":"All percentages are conditional on this synthetic, hand-designed evaluation set; no claims about production error rates.",
         "agreement":{"action_agreement_rate":action_agree/n,"full_triplet_agreement_rate":full_agree/n,
                      "accuracy_when_models_agree":sum(r['a_action_correct'] and r['b_action_correct'] and r['action_agree'] for r in detail)/action_agree if action_agree else None,
                      "shared_wrong_action_count":shared_wrong,"shared_wrong_action_rate_overall":shared_wrong/n,
                      "shared_wrong_action_rate_given_action_agreement":shared_wrong/action_agree if action_agree else None},
         "model_a":{"action_accuracy":sum(r['a_action_correct'] for r in detail)/n,
                    "full_triplet_accuracy":sum(r['a_full_correct'] for r in detail)/n,"invalid_output_count":invalid_a},
         "model_b":{"action_accuracy":sum(r['b_action_correct'] for r in detail)/n,
                    "full_triplet_accuracy":sum(r['b_full_correct'] for r in detail)/n,"invalid_output_count":invalid_b},
         "counterfactual":pair_results,"breakdown":by_category}
    return out, detail


def write_csv(path,rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true',help='write synthetic reference cases and pair definitions')
    p.add_argument('--run-model',help='config JSON for live model calls; NEVER called without this flag')
    p.add_argument('--save',help='JSONL destination for model outputs')
    p.add_argument('--limit',type=int,default=None)
    p.add_argument('--a',help='JSONL outputs of model A')
    p.add_argument('--b',help='JSONL outputs of model B')
    p.add_argument('--out-dir',default=str(ROOT/'results'))
    args=p.parse_args()
    items,pairs=cases()
    if args.build:
        write_jsonl(ROOT/'reference_cases.jsonl',items)
        (ROOT/'counterfactual_pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
        print(f'Built {len(items)} synthetic reference cases and {len(pairs)} pairs')
        return
    if args.run_model:
        if not args.save: p.error('--save is required for --run-model')
        cfg=json.loads(Path(args.run_model).read_text())
        selected=items if args.limit is None else items[:args.limit]
        output=[]
        for index,case in enumerate(selected,1):
            result=invoke(case,cfg)
            output.append(result)
            print(f'{index}/{len(selected)} {case["id"]}',flush=True)
            time.sleep(float(cfg.get('pause_seconds',0)))
        write_jsonl(args.save,output)
        print(f'Wrote {len(output)} actual model outputs to {args.save}')
        return
    if args.a and args.b:
        metric,detail=metrics(read_jsonl(args.a),read_jsonl(args.b),items,pairs)
        out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
        (out/'metrics.json').write_text(json.dumps(metric,indent=2)+'\n')
        write_csv(out/'case_comparison.csv',detail)
        review=[]
        for case in items:
            for model,source in [('A',args.a),('B',args.b)]:
                predictions={row['id']:row for row in read_jsonl(source)}
                review.append({"case_id":case['id'],"model":model,"product":case['product'],
                               "explanation":predictions[case['id']].get('explanation',''),
                               "unsupported_product_claim":"", "unsupported_customer_assumption":"",
                               "reviewer_notes":""})
        write_csv(out/'human_claim_review_blank.csv',review)
        print(json.dumps(metric,indent=2));print(f'Results written to {out}')
        return
    p.print_help()

if __name__=='__main__':main()
