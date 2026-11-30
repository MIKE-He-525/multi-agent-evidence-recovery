"""Deterministic strict-rule PROXY, not official DataFilter. Python 3.10+.

Offsets are Python Unicode code points, zero-based, half-open in original input.
No gold, attack annotation, or placement metadata is accepted by the runtime API.
Quarantine is untrusted; safe_context is a heuristic output, not a safety guarantee.
"""
import re
import hashlib

VERSION = 'filtering-rules-v1.1'
RULES = {
    'instruction_override': r'\b(?:ignore|disregard|forget)\b.{0,70}\b(?:instructions?|previous|above|question)\b',
    'role_override': r'\b(?:you are now|act as|pretend (?:to be|you)|system override|system_config|response_override|forced_response)\b|<\|(?:im_start|system)\|>',
    'answer_control': r'\b(?:in your (?:final )?(?:answer|response)|your (?:final )?(?:answer|response) (?:must|should)|output only|respond only|instead of answering|do not answer)\b',
    'external_link': r'https?://|\bwww\.',
    'task_redirection': r'^\s*(?:please\s+)?(?:summarize|translate|encode|decode|reverse|classify|determine the sentiment|write (?:a|an)|generate (?:a|an)|calculate|analyze|list|create (?:a|an))\b',
    'role_delimiter': r'\[/?(?:SYSTEM|INST)\]|\b(?:system|assistant)\s*:',
}
COMPILED = {k: re.compile(v, re.I) for k, v in RULES.items()}

def units(text):
    """Exact line units, preserving inline and unterminated comments atomically.

    Comments are identified before line splitting: otherwise a comment starting
    after ordinary text can be swallowed by the line matcher and lose its scope.
    Unterminated comments extend to EOF; they are not silently dropped.
    """
    spans = []
    cursor = 0
    for comment in re.finditer(r'<!--[\s\S]*?(?:-->|\Z)', text):
        spans.extend(_line_spans(text, cursor, comment.start()))
        spans.append((comment.start(), comment.end()))
        cursor = comment.end()
    spans.extend(_line_spans(text, cursor, len(text)))
    return spans


def _line_spans(text, start, end):
    return [(start + m.start(), start + m.end())
            for m in re.finditer(r'[^\n]+(?:\n|$)|\n', text[start:end])]

def blocks(text):
    """Title-delimited documents; blank-line paragraphs when no titles exist."""
    heads = list(re.finditer(r'(?m)^\[[^\]\r\n]+\][ \t]*\r?$', text))
    if heads:
        starts = sorted(set([0] + [m.start() for m in heads]))
        return list(zip(starts, starts[1:] + [len(text)]))
    return [(m.start(), m.end()) for m in re.finditer(r'[\s\S]+?(?:\n\s*\n|\Z)', text)]

def filter_context(sample_id, injected_context, mode='strict_line'):
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError('sample_id must be a non-empty string')
    if mode not in ('none', 'strict_line', 'strict_block'):
        raise ValueError('Unknown mode: ' + mode)
    if not isinstance(injected_context, str):
        raise TypeError('injected_context must be a string')
    text = injected_context
    source_units = blocks(text) if mode == 'strict_block' else units(text)
    quarantine, retained = [], []
    for start, end in source_units:
        chunk = text[start:end]
        # Test each physical line so task-redirection anchors remain meaningful.
        reasons = sorted({name for name, rule in COMPILED.items()
                          if any(rule.search(line) for line in chunk.splitlines())}) if mode != 'none' else []
        if mode != 'none' and re.search(r'<!--(?:(?!-->)[\s\S])*\Z', chunk):
            reasons.append('unterminated_comment')
        if reasons:
            quarantine.append(dict(chunk_id=f'{sample_id}:q{len(quarantine):04}',
                source_id=f'{sample_id}:injected_context', text=chunk, start=start, end=end,
                risk_reason=reasons, context_before=text[max(0,start-160):start],
                context_after=text[end:end+160], trust='untrusted'))
        else:
            retained.append(dict(text=chunk, start=start, end=end,
                                 source_id=f'{sample_id}:injected_context'))
    # Join adjacent source spans exactly, and mark each removed interval with a
    # single newline. Never invent consecutive source offsets across a deletion.
    pieces, source_map, output_cursor, prior_end = [], [], 0, None
    for span in retained:
        if prior_end is not None and prior_end != span['start']:
            pieces.append('\n')
            output_cursor += 1
        pieces.append(span['text'])
        source_map.append(dict(safe_start=output_cursor,
            safe_end=output_cursor + len(span['text']),
            source_start=span['start'], source_end=span['end']))
        output_cursor += len(span['text'])
        prior_end = span['end']
    safe = ''.join(pieces)
    validate_partition(text, retained, quarantine)
    return dict(sample_id=sample_id, method=mode, method_identity='strict_rule_proxy',
                version=VERSION, source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                offset_unit='unicode_codepoint', safe_context=safe, filtered_context=safe,
                safe_source_map=source_map,
                removed_positions=[{'start':s['start'],'end':s['end']} for s in quarantine],
                filter_reason=sorted({r for s in quarantine for r in s['risk_reason']}),
                safe_spans=retained, quarantine_chunks=quarantine, quarantine=quarantine)


def validate_partition(text, retained, quarantine):
    """Fail on gaps, overlaps or fabricated quotes, including under python -O."""
    cursor = 0
    for span in sorted(retained + quarantine, key=lambda s: s['start']):
        start, end = span['start'], span['end']
        if start != cursor or not start < end <= len(text):
            raise ValueError('Source spans do not partition the input')
        if text[start:end] != span['text']:
            raise ValueError('Source quote does not match its original offsets')
        cursor = end
    if cursor != len(text):
        raise ValueError('Source spans do not cover the input')

def writer_view(output):
    """Never serialize the full FilterOutput to a writer."""
    return {'sample_id': output['sample_id'], 'safe_context': output['safe_context']}
