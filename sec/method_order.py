"""Outcome-independent seeded Latin-position cycles and frozen order metadata.

Full cycles balance each method across every serial position. A partial cycle
has at most one count of imbalance per position. This is not carryover balance.
The seed namespace excludes outcomes and the requested schedule length.
"""
import numpy as np
from sec.artifacts import canonical_sha256

ALGORITHM='sec-balanced-latin-order-v1'


def order_rule(seed):
    if type(seed) is not int or seed<0:raise ValueError('nonnegative integer order seed required')
    return {'algorithm':ALGORITHM,'seed':seed}


def order_identity(method_ids,seed,stratum):
    rule=order_rule(seed);methods=sorted(method_ids)
    if not methods or any(type(m) is not str or not m for m in methods) or len(set(methods))!=len(methods):
        raise ValueError('unique nonempty method IDs required')
    if not isinstance(stratum,dict):raise ValueError('explicit order stratum required')
    material={'rule':rule,'methods':methods,'stratum':stratum}
    return {**material,'prng':'numpy.PCG64','seed_material_sha256':canonical_sha256([ALGORITHM,material])}


def randomized_orders(method_ids,seed,stratum,count):
    if type(count) is not int or count<0:raise ValueError('nonnegative block count required')
    identity=order_identity(method_ids,seed,stratum);methods=identity['methods'];n=len(methods)
    rng=np.random.Generator(np.random.PCG64(int(identity['seed_material_sha256'],16)))
    result=[]
    while len(result)<count:
        base=[methods[i] for i in rng.permutation(n).tolist()]
        for shift in rng.permutation(n).tolist():
            result.append(tuple(base[(position+shift)%n] for position in range(n)))
            if len(result)==count:break
    return tuple(result)


def ordered_protocol_schedule(schedule,contrast_methods,rule):
    """Order contiguous logical blocks, preserving their declared state sequence.

    Protocol strata are exactly (contrast_id, session_id). Each contrast uses
    its authoritative baseline/SEC pair; no pair is inherited from the primary.
    This function builds a plan; validation compares it to the stored array.
    """
    from itertools import groupby
    from collections import Counter
    keys=('contrast_id','document_id','session_id','position','tape_id','repeat')
    if not isinstance(rule,dict) or rule!=order_rule(rule.get('seed')):
        raise ValueError('versioned method order rule required')
    chunks=[];seen=set();counts=Counter()
    try:
        grouped=groupby(schedule,key=lambda row:tuple(row[k] for k in keys))
        for key,group in grouped:
            rows=list(group);contrast=key[0];pair=contrast_methods[contrast]
            methods=(pair['baseline_id'],pair['sec_id'])
            if (key in seen or len(set(methods))!=2 or len(rows)!=2
                or {r['method_id'] for r in rows}!=set(methods)):
                raise ValueError('unpaired, duplicate or noncontiguous method blocks')
            seen.add(key);stratum=(contrast,key[2]);counts[stratum]+=1
            chunks.append((stratum,{r['method_id']:r for r in rows}))
    except KeyError as error:raise ValueError('complete protocol cell and method pair required') from error
    orders={key:iter(randomized_orders((contrast_methods[key[0]]['baseline_id'],contrast_methods[key[0]]['sec_id']),
        rule['seed'],{'contrast_id':key[0],'session_id':key[1]},count)) for key,count in counts.items()}
    return [dict(rows[method]) for stratum,rows in chunks for method in next(orders[stratum])]
