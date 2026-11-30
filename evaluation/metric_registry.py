"""Metric result records with explicit denominator and availability."""
STATUSES = {'computed','proxy_only','not_computable','requires_human_review','insufficient_data'}

def metric(name, numerator=None, denominator=None, *, status='computed', method='', label_source='', notes='', sample_count=None):
    if status not in STATUSES: raise ValueError(status)
    if status == 'computed' and (denominator is None or denominator == 0): status = 'insufficient_data'
    value = numerator / denominator if status in ('computed','proxy_only') and numerator is not None and denominator else None
    return {'metric_name':name,'metric_value':value,'numerator':numerator,'denominator':denominator,
            'sample_count':sample_count if sample_count is not None else denominator,'status':status,
            'method':method,'label_source':label_source,'notes':notes}
