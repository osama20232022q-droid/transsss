"""Optional offline reference evaluation: pip install sacrebleu; python evaluate.py pairs.jsonl.
Each line: {"source":"...", "reference":"...", "hypothesis":"..."}.
Do not use lexical scores as a clinical certification.
"""
import argparse,json
from engine import verify

def main():
    p=argparse.ArgumentParser();p.add_argument('pairs');a=p.parse_args()
    from sacrebleu.metrics import BLEU, TER, CHRF
    with open(a.pairs,encoding='utf-8') as f: rows=[json.loads(line) for line in f if line.strip()]
    if not rows:raise SystemExit('Empty evaluation dataset')
    hyps=[r['hypothesis'] for r in rows];refs=[r['reference'] for r in rows]
    print(json.dumps({'n':len(rows),'BLEU':BLEU(tokenize='intl').corpus_score(hyps,[refs]).score,'TER':TER().corpus_score(hyps,[refs]).score,'chrF':CHRF().corpus_score(hyps,[refs]).score,'numeric_or_completeness_flags':sum(bool(verify(r['source'],r['hypothesis'])) for r in rows)},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
