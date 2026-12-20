"""Checkpoint stability checks for fixed-width CLING. The decision uses no class labels.

Supply the ELBO and joint comparison with the previous checkpoint every 250
sweeps. For the first observation only (250) set valid and same_raw to False
and supply None for both cosines and both drifts. For later comparisons, valid
must certify nonempty, nonfallback raw selections and defined matching at both
endpoints. same_raw means exactly the same raw threshold mask, including column
identity. Full and retained drifts use the norm of the observed centered data.

.standard and .quick record the first qualifying sweep under the respective
policies. Neither implies a global optimum. For follow-up validation keep
calling add after qualification. Absence of qualification is not convergence.
"""

import math
import operator
import sys

_ANGLE = math.acos(0.9999)


def _integer(x):
    if isinstance(x, bool):
        raise ValueError("Integer required")
    return operator.index(x)


def _angle(c):
    c = float(c)
    if not math.isfinite(c) or abs(c) > 1 + 1e-10:
        raise ValueError("Invalid cosine")
    return math.acos(max(-1.0, min(1.0, c)))


def _drift(d):
    d = float(d)
    if not math.isfinite(d) or d < 0:
        raise ValueError("Invalid reconstruction change")
    return d


class Monitor:
    def __init__(self, nobs):
        self.nobs = _integer(nobs)
        if self.nobs <= 0:
            raise ValueError("nobs must be positive")
        self.standard = self.quick = self.passed = None
        self.last = 0
        self._prev = None
        self._streak = 0
        self._buf = []

    def add(self, t, elbo, valid, same_raw, z_min, w_min, full_drift, retained_drift):
        """Record one observation. Returns the same value as .passed."""
        t = _integer(t)
        if t != self.last + 250:
            raise ValueError("Expected consecutive 250-sweep checkpoints")
        score = float(elbo)
        if not math.isfinite(score):
            raise ValueError("Nonfinite ELBO")
        if self._prev is not None:
            diff = score - self._prev
            if not math.isfinite(diff):
                raise ValueError("Nonfinite ELBO change")
            drop = diff < -max(1e-10 * self.nobs, 128 * sys.float_info.epsilon * abs(self._prev))
            usable = bool(valid and same_raw and not drop and abs(diff) < 5e-7 * 250 * self.nobs)
            if valid:
                values = (_angle(z_min), _angle(w_min), _drift(full_drift), _drift(retained_drift))
            else:
                values = (0.0, 0.0, 0.0, 0.0)
            self._buf.append((usable, self._prev, *values))
        self._prev = score
        self.last = t
        self.passed = None
        if t % 2000:
            return None
        buf, self._buf = self._buf, []
        self.passed = False
        # The first block lacks a comparison for sweep 250. It cannot pass.
        # Evaluate sums of angular and normalized reconstruction changes
        # separately over the first and last 1,000 sweeps in a block.
        if len(buf) == 8 and all(v[0] for v in buf):
            halves = [
                tuple(math.fsum(v[k] for v in group) for k in (2, 3, 4, 5))
                for group in (buf[:4], buf[4:])
            ]
            a, b = (max(h[0], h[1]) for h in halves)
            self.passed = max(a, b) <= _ANGLE and max(max(h[2], h[3]) for h in halves) <= 0.001
        self._streak = self._streak + 1 if self.passed else 0
        if self.standard is None and self._streak >= 3:
            self.standard = t
        if self.quick is None and self.passed:
            quiet = (
                b <= 0.1 * _ANGLE
                and (b <= 0.5 * a or b < 1e-6)
                and abs(score - buf[4][1]) < 1e-8 * 1000 * self.nobs
            )
            if self._streak >= 3 or quiet:
                self.quick = t
        return self.passed
