"""Log-domain sequential squeeze and residual-race decision engines.

The engine never materializes real masses. Rational fixtures supply refinable
logs of their exact rational envelopes. Real heads freeze outer log endpoints
before drawing; the full comparator must use precisely the same box.
"""
from fractions import Fraction as F
from time import perf_counter, perf_counter_ns
from sec.exact_codec import encode_fraction, decode_fraction
from sec.contracts import Interval, SampleResult
from sec.intervals_cpu import intersect, NumericalIntegrityError
from sec.log_domain import point, add, sub, log_positive, logsumexp, logaddexp, logdiffexp
from sec.mass_tapes import DrawTapes
from sec.random_tape import AddressExhausted
from sec.failures import describe_failure
from sec.recovery_control import safe_point, InterruptedSample


class RationalBox:
    guarantee = "ideal_theorem"
    certificate_id = "positive-rational-box-v1"
    def __init__(self, lower, upper, query, state):
        if not lower or len(lower) != len(upper) or any(not isinstance(x, F) for x in (*lower, *upper)):
            raise ValueError("positive exact Fraction boxes required")
        if any(not 0 < a <= b for a,b in zip(lower, upper)):
            raise ValueError("invalid rational mass box")
        self.lower, self.upper, self.query, self.state = lower, upper, query, state
        self.n = len(lower)
        self.zero_width = {i for i in range(self.n) if lower[i] == upper[i]}
        self.known_values = dict(getattr(query, "known_values", {}))
        for i, value in self.known_values.items():
            if type(i) is not int or not 0 <= i < self.n or not isinstance(value, F) or not lower[i] <= value <= upper[i]:
                raise ValueError("invalid known rational target certificate")
        self.cache = state.setdefault("exact_mass_cache", {})
        self.identity = [list(map(encode_fraction, lower)), list(map(encode_fraction, upper)), {str(i): encode_fraction(x) for i,x in self.known_values.items()}]
    def a(self, i, p):
        return log_positive(point(self.lower[i]), p)
    def b(self, i, p):
        return log_positive(point(self.upper[i]), p)
    def x(self, i, p):
        if i in self.zero_width:
            return self.a(i, p)
        if i in self.known_values:
            return log_positive(point(self.known_values[i]), p)
        key = str(i)
        if key not in self.cache:
            value = self.query(i)
            if not isinstance(value, F) or not self.lower[i] <= value <= self.upper[i]:
                raise NumericalIntegrityError("queried exact mass violates rational box")
            self.cache[key] = encode_fraction(value)
        return log_positive(point(decode_fraction(self.cache[key])), p)


class RealBox:
    guarantee = "certified_real_head"
    certificate_id = "real-log-envelope-v1"
    def __init__(self, lower, upper, oracle, state):
        if not lower or len(lower) != len(upper):
            raise ValueError("nonempty matching log boxes required")
        if getattr(oracle, "mass_semantics", "real_log_mass") != "real_log_mass":
            raise ValueError("oracle must enclose real log masses, not rounded exponentials")
        self.lower, self.upper = tuple(point(a.lo) for a in lower), tuple(point(b.hi) for b in upper)
        if any(a.lo > b.lo for a,b in zip(self.lower, self.upper)):
            raise ValueError("reversed frozen log box")
        self.n = len(lower)
        self.zero_width = {i for i in range(self.n) if self.lower[i] == self.upper[i]}
        self.known_values = dict(getattr(oracle, "known_log_masses", {}))
        for i,value in self.known_values.items():
            if type(i) is not int or not 0 <= i < self.n or not isinstance(value, F) or not self.lower[i].lo <= value <= self.upper[i].hi:
                raise ValueError("invalid known exact log-mass certificate")
        self.state = state
        self.oracle = oracle.new_draw(state.setdefault("exact_log_cache", {})) if hasattr(oracle, "new_draw") else oracle
        self.cache = state.setdefault("log_interval_cache", {})
        self.identity = [list(encode_fraction(a.lo) for a in self.lower), list(encode_fraction(b.lo) for b in self.upper), {str(i): encode_fraction(x) for i,x in self.known_values.items()}]
        if hasattr(oracle, "asset"):
            self.identity.append([oracle.asset.weight_sha256, oracle.asset.certificate_id, list(oracle.asset.support_row_ids), str(oracle.h), encode_fraction(oracle.temperature), encode_fraction(oracle.shared_shift)])
    def a(self, i, p):
        return self.lower[i]
    def b(self, i, p):
        return self.upper[i]
    def x(self, i, p):
        if i in self.zero_width:
            return self.lower[i]
        if i in self.known_values:
            return point(self.known_values[i])
        key = str(i)
        old = self.cache.get(key)
        if old and old[2] >= p:
            return Interval(decode_fraction(old[0]), decode_fraction(old[1]))
        value = self.oracle.log_mass_interval(i, p)
        self.state["oracle_refinement_calls"] = self.state.get("oracle_refinement_calls", 0)+1
        if not isinstance(value, Interval):
            raise TypeError("oracle must return a directed real-log Interval")
        value = intersect(value, Interval(self.lower[i].lo, self.upper[i].hi))
        if old:
            value = intersect(value, Interval(decode_fraction(old[0]), decode_fraction(old[1])))
        self.cache[key] = [encode_fraction(value.lo), encode_fraction(value.hi), p]
        return value


class Engine:
    def __init__(self, box, tapes, full=False):
        self.started = perf_counter()
        self.box, self.state, self.full = box, tapes, full
        self.tapes = DrawTapes(tapes)
        self.control = self.state.setdefault('control', {'phase': 'start', 'precision_bits': 128,
            'attempt': 0, 'candidates': [], 'scan_index': 0, 'surviving': []})
        self.p = self.control['precision_bits']
        self.candidates = self.control['candidates']
        self.attempt = self.control['attempt']
        self.distributions = self.state.setdefault('distributions', {})
        self._decoded_distributions = {}
        self._expression = None
        self._expression_index = 0
        self.state.setdefault('recovery_policy', 'current phase; retained distributions/caches; interrupted arithmetic expression re-evaluated and charged')

    def checkpoint(self):
        self.control.update(precision_bits=self.p, attempt=self.attempt, candidates=self.candidates)
        safe_point()

    @staticmethod
    def dump(value):
        return [encode_fraction(value.lo), encode_fraction(value.hi)]

    @staticmethod
    def load(value):
        return Interval(decode_fraction(value[0]), decode_fraction(value[1]))
    def evaluate(self, work, expression):
        """Memoize a logical operand and its ordered uniform calls across retry.

        Completed operands are retained. Incomplete deterministic arithmetic is
        re-evaluated and charged, using the same already-returned uniform
        intervals. Separate calls in ordinary execution remain separate calls.
        """
        if 'value' in work:
            return self.load(work['value'])
        previous = self._expression, self._expression_index
        self._expression, self._expression_index = work.setdefault('uniform_calls', {}), 0
        try:
            value = expression()
            work['value'] = self.dump(value)
            return value
        finally:
            self._expression, self._expression_index = previous

    def uniform(self, name, p):
        if self._expression is None:
            return self.tapes.uniform(name, p)
        index = str(self._expression_index)
        self._expression_index += 1
        call = self._expression.setdefault(index, {'name': name, 'precision_bits': p})
        if (call['name'], call['precision_bits']) != (name, p):
            raise ValueError('resumed arithmetic uniform call order changed')
        if 'value' not in call:
            self.tapes.uniform_into(name, p, call)
        return self.load(call['value'])

    def log_uniform(self, name, p):
        u = self.uniform(name, p)
        # Near one requires enough conversion precision for a strictly negative
        # log; the geometry's rational denominator controls that requirement.
        return log_positive(u, max(p, u.lo.denominator.bit_length()+2, u.hi.denominator.bit_length()+2))
    def e(self, name, p):
        lu = self.log_uniform(name, p)
        return log_positive(Interval(-lu.hi, -lu.lo), p)
    def distribution(self, bound, p):
        """Directed true-exp prefixes, cached only in this draw at precision p.

        A common exact shift cancels from inverse-CDF comparisons. Prefixes
        remain intervals for real masses, never exact rounded exponentials.
        """
        key = f'{bound.__name__}:{p}'
        item = self.distributions.setdefault(key, {'values': [], 'prefixes': [], 'complete': False})
        if not item['complete']:
            from sec import log_domain
            started = perf_counter_ns()
            try:
                while len(item['values']) < self.box.n:
                    item['values'].append(self.dump(bound(len(item['values']), p)))
                    self.checkpoint()
                if 'shift' not in item:
                    item['shift'] = encode_fraction(max(self.load(value).hi for value in item['values']))
                shift = decode_fraction(item['shift'])
                total = self.load(item['prefixes'][-1]) if item['prefixes'] else point(0)
                while len(item['prefixes']) < self.box.n:
                    value = self.load(item['values'][len(item['prefixes'])])
                    total = add(total, log_domain.exp_nonpositive(sub(value, point(shift)), p))
                    item['prefixes'].append(self.dump(total))
                    self.state['envelope_exp_evaluations'] = self.state.get('envelope_exp_evaluations', 0)+1
                    self.checkpoint()
                item['log_total'] = self.dump(add(point(shift), log_positive(total, p)))
                item['complete'] = True
            finally:
                self.state['envelope_setup_seconds'] = self.state.get('envelope_setup_seconds', 0)+(perf_counter_ns()-started)*1e-9
        if key not in self._decoded_distributions:
            self._decoded_distributions[key] = ([self.load(value) for value in item['prefixes']], self.load(item['log_total']))
        return self._decoded_distributions[key]
    def lower_sum(self, p):
        return self.distribution(self.box.a,p)[1]
    def t(self, p):
        return sub(self.e("baseline-clock", p), self.lower_sum(p))
    def threshold(self, i, p):
        return logaddexp(self.box.a(i,p), sub(self.e(f"residual-clock:{i}",p), self.t(p)), p)
    def compare(self, left, right):
        while True:
            work = self.control.setdefault('comparison', {'precision_bits': self.p, 'left': {}, 'right': {}})
            if work['precision_bits'] != self.p:
                raise ValueError('pending comparison precision mismatch')
            a = self.evaluate(work['left'], lambda: left(self.p))
            b = self.evaluate(work['right'], lambda: right(self.p))
            if a.hi < b.lo or a.lo > b.hi:
                self.control.pop('comparison')
                return -1 if a.hi < b.lo else 1
            self.control.pop('comparison')
            self.p *= 2
            self.checkpoint()
    def categorical(self, bound, name):
        from sec.log_domain import mul
        while True:
            prefixes,_=self.distribution(bound,self.p)
            work = self.control.setdefault('categorical', {'name': name, 'precision_bits': self.p, 'cut': {}})
            if (work['name'], work['precision_bits']) != (name, self.p):
                raise ValueError('pending categorical identity mismatch')
            cut = self.evaluate(work['cut'], lambda: mul(self.uniform(name,self.p),prefixes[-1]))
            previous=point(0)
            for i,prefix in enumerate(prefixes):
                if previous.hi<cut.lo and cut.hi<prefix.lo:
                    self.control.pop('categorical')
                    return i
                previous=prefix
            self.control.pop('categorical')
            self.p*=2
            self.checkpoint()
    def _full_rows(self):
        while self.control['scan_index'] < self.box.n:
            self.box.x(self.control['scan_index'], self.p)
            self.control['scan_index'] += 1
            self.checkpoint()

    def squeeze(self):
        if self.box.n == 1:
            return 0
        c = self.control
        if c['phase'] == 'start':
            c['phase'] = 'full_rows' if self.full else 'proposal'
        if c['phase'] == 'full_rows':
            self._full_rows()
            c['phase'] = 'proposal'
        while True:
            self.checkpoint()
            if c['phase'] == 'proposal':
                c['label'] = self.categorical(self.box.b, f"proposal-label:{self.attempt}")
                c['phase'] = 'exact_test' if self.full else 'lower_test'
                self.checkpoint()
            i = c['label']
            def height(p):
                return add(self.box.b(i,p), self.log_uniform(f"proposal-height:{self.attempt}",p))
            if c['phase'] == 'lower_test':
                decision = self.compare(height, lambda p: self.box.a(i,p))
                c['phase'] = 'accepted' if decision < 0 else 'exact_test'
                self.checkpoint()
            if c['phase'] == 'exact_test':
                decision = self.compare(height, lambda p: self.box.x(i,p))
                c['phase'] = 'accepted' if decision < 0 else 'rejected'
                self.checkpoint()
            if c['phase'] == 'accepted':
                return i
            self.attempt += 1
            c['phase'] = 'proposal'

    def race(self):
        if self.box.n == 1:
            return 0
        c = self.control
        if c['phase'] == 'start':
            c['baseline_label'] = self.categorical(self.box.a, "baseline-label")
            c['phase'] = 'full_rows' if self.full else 'candidate_scan'
            self.checkpoint()
        J = c['baseline_label']
        if c['phase'] == 'full_rows':
            self._full_rows()
            self.candidates = [i for i in range(self.box.n) if i not in self.box.zero_width]
            c.update(phase='survivor_scan', scan_index=0)
            self.checkpoint()
        if c['phase'] == 'candidate_scan':
            while c['scan_index'] < self.box.n:
                i = c['scan_index']
                if i not in self.box.zero_width and self.compare(lambda p: self.box.b(i,p), lambda p: self.threshold(i,p)) > 0:
                    self.candidates.append(i)
                c['scan_index'] += 1
                self.checkpoint()
            c.update(phase='survivor_scan', scan_index=0)
        if all(i == J for i in self.candidates):
            return J
        if c['phase'] == 'survivor_scan':
            while c['scan_index'] < len(self.candidates):
                i = self.candidates[c['scan_index']]
                if 'survives' not in c:
                    c['survives'] = self.compare(lambda p: self.box.x(i,p), lambda p: self.threshold(i,p)) > 0
                    self.checkpoint()
                if c['survives']:
                    while self.box.x(i,self.p).lo <= self.box.a(i,self.p).hi:
                        self.p *= 2
                        self.checkpoint()
                    c['surviving'].append(i)
                c.pop('survives')
                c['scan_index'] += 1
                self.checkpoint()
            c['events'] = [[None, J]]+[[i,i] for i in c['surviving']]
            c['phase'] = 'event_race'
        while True:
            self.checkpoint()
            events = c['events']
            if len({label for _,label in events}) == 1:
                return events[0][1]
            clocks = c.setdefault('clocks', [])
            while len(clocks) < len(events):
                i, label = events[len(clocks)]
                work = c.setdefault('event_work', {})
                clock = self.evaluate(work, lambda: self.t(self.p) if i is None else sub(self.e(f"residual-clock:{i}",self.p), logdiffexp(self.box.x(i,self.p),self.box.a(i,self.p),self.p)))
                clocks.append(self.dump(clock))
                c.pop('event_work')
                self.checkpoint()
            values = list(map(self.load, clocks))
            min_upper = min(clock.hi for clock in values)
            c['events'] = [event for event,clock in zip(events,values) if clock.lo <= min_upper]
            c.pop('clocks')
            self.p *= 2
    def run(self, method):
        try:
            token = self.race() if method == "residual_race" else self.squeeze()
        except (AddressExhausted, MemoryError, InterruptedSample) as exc:
            self.control.update(precision_bits=self.p, attempt=self.attempt, candidates=self.candidates)
            self.state["status"] = "unresolved"
            return SampleResult(None,"unresolved",self.box.guarantee,self.box.certificate_id,
                                {**self.telemetry(method), "failure_reason":type(exc).__name__, "failure_message":str(exc), "failure":describe_failure(exc)},self.state)
        self.state["status"] = "complete"
        return SampleResult(token,"certified",self.box.guarantee,self.box.certificate_id,self.telemetry(method),None)
    def telemetry(self, method):
        self.state["elapsed_seconds"] = self.state.get("elapsed_seconds", 0) + perf_counter() - self.started
        exact=self.state.get("exact_log_cache", {})
        packed={key for key,value in exact.items() if isinstance(value,dict) and value.get('source')=='packed'}
        rows = (set(self.box.cache) | set(exact))-packed
        return {"method":method, "elapsed_seconds":self.state["elapsed_seconds"], "original_row_reads":len(rows), "distinct_original_rows":sorted(map(int,rows)), "packed_refinement_rows":sorted(map(int,packed)),
                "oracle_refinement_calls":self.state.get("oracle_refinement_calls",0),
                "envelope_setup_seconds":self.state.get("envelope_setup_seconds",0),
                "envelope_exp_evaluations":self.state.get("envelope_exp_evaluations",0),
                "precision_bits":self.p, "attempts":self.attempt+1 if method == "squeeze" else 0,
                "tapes":self.state["cursors"], "candidate_rows":self.candidates, "phase":self.control['phase'],
                "recovery_policy":self.state['recovery_policy'], "box_semantics":"exact rational masses" if isinstance(self.box,RationalBox) else "frozen rational outer log endpoints"}


def _run(method, lower, upper, source, tapes, box_type, full=False):
    if tapes.get("status") == "complete":
        # A fresh call, even with identical state/tapes, cannot inherit a row
        # cache from a previous measured draw. Prefix replay remains unchanged.
        for key in ("exact_mass_cache","exact_log_cache","log_interval_cache","oracle_refinement_calls","binding","elapsed_seconds","envelope_setup_seconds","envelope_exp_evaluations","control","distributions","recovery_policy"):
            tapes.pop(key,None)
    box = box_type(lower,upper,source,tapes)
    binding = [method, full, box.identity]
    if "binding" in tapes and tapes["binding"] != binding:
        raise ValueError("resume box/method/target differs from unfinished draw")
    tapes["binding"], tapes["status"] = binding,"running"
    return Engine(box,tapes,full).run(method)


def run_rational(method, lower, upper, query, tapes, *, full=False):
    return _run(method,lower,upper,query,tapes,RationalBox,full)


def run_real(method, lower, upper, oracle, tapes, *, full=False):
    return _run(method,lower,upper,oracle,tapes,RealBox,full)
