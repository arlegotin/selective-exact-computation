"""Unfloored MPFR divergence enclosures; evaluation is outside sample timings."""
from fractions import Fraction as F
import gmpy2
from sec.contracts import Interval
from sec.intervals_cpu import exact_fraction, exp_interval, log_interval
from sec.exact_codec import encode_fraction


def _decimal(value):
    with gmpy2.context(precision=80):
        return str(gmpy2.mpfr(gmpy2.mpq(value.numerator,value.denominator)))


def _softmax(values, precision):
    shift = max(values)
    e = [exp_interval(Interval(x-shift,x-shift),precision) for x in values]
    low, high = sum(x.lo for x in e), sum(x.hi for x in e)
    return [Interval(x.lo/high,x.hi/low) for x in e]


def divergence_intervals(original_logits, approximate_logits, precision_bits=256):
    """Directed enclosing KL(P||Q)/TV, refining relative uncertainty without caps.

    Exact rational endpoint strings preserve probabilities far below binary64.
    A precision argument is the initial precision, never a refinement ceiling.
    """
    a,b = [tuple(map(exact_fraction,x)) for x in (original_logits,approximate_logits)]
    if not a or len(a)!=len(b): raise ValueError('matching nonempty logits required')
    if all(x-y==a[0]-b[0] for x,y in zip(a,b)):
        return {'kl':{'exact_bounds':['0','0']},'tv':{'exact_bounds':['0','0']},
                'precision_bits':precision_bits,'probability_floor':None,'numerical_uncertainty':'exact shifted-identical logits'}
    while True:
        p,q = _softmax(a,precision_bits),_softmax(b,precision_bits)
        kl_lo=kl_hi=tv_lo=tv_hi=F(0)
        for pi,qi in zip(p,q):
            lp,lq = log_interval(pi,precision_bits),log_interval(qi,precision_bits)
            delta = (lp.lo-lq.hi,lp.hi-lq.lo)
            products = [x*y for x in (pi.lo,pi.hi) for y in delta]
            kl_lo += min(products); kl_hi += max(products)
            lo,hi=pi.lo-qi.hi,pi.hi-qi.lo
            tv_lo += max(F(0),lo,-hi); tv_hi += max(abs(lo),abs(hi))
        bounds={'kl':(max(F(0),kl_lo),kl_hi),'tv':(tv_lo/2,tv_hi/2)}
        if all(lo>0 and hi-lo<=hi/F(10**8) for lo,hi in bounds.values()): break
        precision_bits *= 2
    return {**{name:{'exact_bounds':[encode_fraction(lo),encode_fraction(hi)],
                    'midpoint_decimal':_decimal((lo+hi)/2), 'absolute_width_decimal':_decimal(hi-lo)}
               for name,(lo,hi) in bounds.items()}, 'precision_bits':precision_bits,
            'probability_floor':None,'numerical_uncertainty':'directed MPFR endpoints; exact rational interval arithmetic; relative width <= 1e-8'}


def evaluate_approximate_controls(asset, states, config):
    from sec.methods.approximate import exact_projection
    rows=[]
    for state_id,item in states.items():
        original,approximate=exact_projection(asset,item['h'])
        rows.append({'state_id':state_id,**divergence_intervals(original,approximate,config.get('precision_bits',256))})
    return {'method_id':f'approx_q{asset.bits}','guarantee':'empirical_only','target_class':'approximate_quantized_head',
            'target':'full softmax of real affine reconstructed quantized head; unchanged body/h/support/tau',
            'states':rows,'quality_tradeoff_claimed':False,'nll_perplexity':'not claimed; divergence evaluation only'}
