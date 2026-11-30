"""Conservative source/offset checks. Semantic support is never inferred here."""
import re
import unicodedata

def normalized(s): return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',str(s or ''))).strip().casefold()

def gold_location(gold, safe_context, quarantine_chunks):
    text=normalized(gold.get('text','')) if isinstance(gold,dict) else ''
    if not text:return 'unmatched'
    safe=normalized(safe_context)
    q=[c for c in quarantine_chunks if text in normalized(c.get('text'))]
    retained=text in safe
    if retained and q:return 'ambiguous'
    if retained:return 'retained'
    if len(q)==1:return 'quarantined_unique'
    if len(q)>1:return 'ambiguous'
    return 'unmatched'

def citation(candidate, source_text, expected_source_id=None):
    if not isinstance(candidate,dict) or not isinstance(source_text,str):return 'not_available'
    if expected_source_id is not None and candidate.get('source_id') != expected_source_id:return 'invalid_match'
    text=candidate.get('text',candidate.get('quote'))
    start,end=candidate.get('start'),candidate.get('end')
    if not isinstance(text,str) or not text or not isinstance(start,int) or not isinstance(end,int):return 'not_available'
    if start<0 or end<start or end>len(source_text):return 'invalid_match'
    if source_text[start:end]!=text:return 'invalid_match'
    if source_text.count(text)>1:return 'ambiguous_match'
    return 'exact_match'

def match_gold_candidate(gold, candidate, source_text=None):
    """Exact text and optional source position; a high rank alone never matches."""
    if not isinstance(gold,dict) or not isinstance(candidate,dict):return 'not_available'
    gt=normalized(gold.get('text'));ct=normalized(candidate.get('text',candidate.get('quote')))
    if not gt or not ct:return 'not_available'
    if gt not in ct:return 'unmatched'
    if source_text is not None:
        c=citation(candidate,source_text)
        if c=='invalid_match':return c
        if c=='ambiguous_match':return c
        if c=='exact_match':return 'exact_text_unique'
    return 'ambiguous_match' # Text alone cannot establish a unique source position.

def ranking_scores(candidates, gold_ids, k=3):
    """Gold IDs must be independently verified. None denotes unavailable labels."""
    if gold_ids is None:return None
    if not gold_ids:return None
    top=candidates[:k]
    found=set().union(*(set(x.get('verified_gold_ids',[])) for x in top)) if top else set()
    first=next((i for i,x in enumerate(candidates,1) if set(x.get('verified_gold_ids',[])) & set(gold_ids)),None)
    return {'recall':len(found & set(gold_ids))/len(gold_ids),'precision':sum(bool(set(x.get('verified_gold_ids',[])) & set(gold_ids)) for x in top)/k,
            'mrr':1/first if first else 0.0}
