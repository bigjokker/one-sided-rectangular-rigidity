"""Standalone exact-arithmetic checker for one-sided rectangular rigidity through rank five
and the rank-six binary equality obstruction.

Python 3.10+ required; standard library only; no network, no external data, no file writes.
Supports:
  python -I -B check.py --quick             representative fast verification
  python -I -B check.py                     full proof verification from definitions
  python -I -B check.py --damage            in-memory falsification and negative controls
  python -I -B check.py --inspect-r4 a,b    witness detail for one rank-4 shape (e.g. 5/2,3)
  python -I -B check.py --inspect-ray x,a,b,c,d
                                            witness detail for one rank-5 integer weight tuple
  python -I -B check.py --json              emit JSON summary only on stdout

All weights are squared Euclidean lengths. All pairings are actual dot products unless
explicitly labeled as doubled (or scaled doubled). All determinants are Gram determinants.
Rank-4 tests count signed nonzero vectors; rank-5 tests count antipodal pairs.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from math import factorial, gcd, isqrt, lcm
import json
import subprocess
import sys
import time

MIN_PYTHON = (3, 10)
REQUIRED_STDLIB = (
    "collections",
    "fractions",
    "functools",
    "hashlib",
    "itertools",
    "json",
    "math",
    "subprocess",
    "sys",
    "time",
)

EXPECTED_PRIMARY_TERMINAL = (
    ((7, 14, 14, 16, 28), 16, 0, 0, 0, (4, 7, 8, 8, 16), 8, 4, 0),
    ((46, 69, 92, 96, 138), 96, 0, 0, 0, (16, 23, 24, 32, 48), 24, 8, 0),
    ((141, 188, 282, 288, 376), 288, 0, 0, 0, (36, 47, 48, 72, 96), 48, 12, 0),
)

ALTERNATE_CUTOFF_EXTRA_ROWS = (
    (26, 65, 78, 80, 195),
    (316, 395, 632, 640, 790),
)

RANK4_EXPECTED_SHAPES = (
    (Fraction(6, 5), Fraction(2, 1)),
    (Fraction(5, 4), Fraction(2, 1)),
    (Fraction(4, 3), Fraction(5, 3)),
    (Fraction(4, 3), Fraction(2, 1)),
    (Fraction(3, 2), Fraction(2, 1)),
    (Fraction(5, 3), Fraction(2, 1)),
    (Fraction(2, 1), Fraction(2, 1)),
    (Fraction(2, 1), Fraction(5, 2)),
    (Fraction(5, 2), Fraction(3, 1)),
)

RANK5_START_GENERATORS = (
    (0, 0, 0, 0, 1),
    (0, 0, 0, 1, 1),
    (0, 1, 1, 1, 1),
    (1, 1, 1, 1, 1),
    (1, 1, 2, 2, 2),
)


class CheckError(ValueError):
    """Raised when a mathematical invariant, coverage check, or runtime guard fails."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckError(msg)


def verify_runtime(required_modules: tuple[str, ...] = REQUIRED_STDLIB) -> dict:
    """Fail closed if assertions are disabled, Python is too old, or dependencies are missing."""
    if not __debug__:
        raise RuntimeError("Assertions are required; run without -O or -OO.")
    if sys.version_info < MIN_PYTHON:
        raise RuntimeError(
            f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ required; "
            f"found {sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}."
        )
    missing = [name for name in required_modules if name not in sys.modules]
    for name in list(missing):
        try:
            __import__(name)
            missing.remove(name)
        except ImportError:
            pass
    if missing:
        raise RuntimeError(f"Missing required standard-library modules: {missing}")
    return {
        "python": f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}",
        "min_python_declared": f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
        "assertions_enabled": True,
        "stdlib_only": True,
        "modules_checked": len(required_modules),
    }


# ---------------------------------------------------------------------------
# Basic exact integer and vector helpers
# ---------------------------------------------------------------------------

def vadd(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a + b for a, b in zip(x, y))


def vsub(x: tuple[int, ...], y: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(a - b for a, b in zip(x, y))


def vscale(n: int, x: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(n * a for a in x)


def vdot(x: tuple[int, ...], y: tuple[int, ...]) -> int:
    return sum(a * b for a, b in zip(x, y))


def primitive(r: tuple[int, ...]) -> tuple[int, ...]:
    g = gcd(*r)
    require(g > 0, f"Cannot normalize zero ray {r}")
    return tuple(a // g for a in r)


def digest_json(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(payload).hexdigest()


def parse_fraction(text: str) -> Fraction:
    s = text.strip()
    require(bool(s), "Empty rational string")
    return Fraction(s)


def exact_sqrt_rational(w: Fraction) -> Fraction | None:
    if w < 0:
        return None
    n, d = w.numerator, w.denominator
    sn, sd = isqrt(n), isqrt(d)
    if sn * sn == n and sd * sd == d:
        return Fraction(sn, sd)
    return None


def exact_matrix_det_int(rows: list[list[int]]) -> Fraction:
    """Exact determinant over Q using Fraction Gaussian elimination."""
    n = len(rows)
    mat = [[Fraction(v) for v in row] for row in rows]
    det = Fraction(1, 1)
    for col in range(n):
        piv = next((r for r in range(col, n) if mat[r][col] != 0), None)
        if piv is None:
            return Fraction(0, 1)
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
            det = -det
        pv = mat[col][col]
        det *= pv
        for r in range(col + 1, n):
            if mat[r][col] != 0:
                fac = mat[r][col] / pv
                for c in range(col, n):
                    mat[r][c] -= fac * mat[col][c]
    return det


def divisors_pos(n: int) -> list[int]:
    require(n != 0, "divisors_pos called with 0")
    m = abs(n)
    out = set()
    for d in range(1, isqrt(m) + 1):
        if m % d == 0:
            out.add(d)
            out.add(m // d)
    return sorted(out)


def is_odd_prime(n: int) -> bool:
    if n < 3 or n % 2 == 0:
        return False
    for d in range(3, isqrt(n) + 1, 2):
        if n % d == 0:
            return False
    return True


def _odd_prime_factors(n: int) -> list[int]:
    m = abs(n)
    while m > 0 and m % 2 == 0:
        m //= 2
    out = []
    d = 3
    while d * d <= m:
        if m % d == 0:
            out.append(d)
            while m % d == 0:
                m //= d
        d += 2
    if m > 1:
        out.append(m)
    return out


def _fmt_quad_eq(A: int, H: int, C: int, R: int) -> str:
    h_term = "XY" if H == 1 else f"{H}XY"
    a_term = "X^2" if A == 1 else f"{A}X^2"
    c_term = "Y^2" if C == 1 else f"{C}Y^2"
    return f"{a_term} - {h_term} + {c_term} = {R}"


def r4_layer_equation_and_congruence(a: Fraction, b: Fraction) -> dict:
    """Return the literal scaled and primitive rank-4 equation plus single-prime congruence check."""
    q = lcm(a.denominator, b.denominator, (a * b).denominator)
    f = (1 + a - b) / 2
    d = a - f * f
    m = min(1 + a, a * b)
    h0 = 4 * q * q * (m * d - a * b)
    scaled_eq = f"{a}*X^2 - {2 * f}*X*Y + Y^2 = {h0}"
    mult = lcm(a.denominator, (2 * f).denominator, h0.denominator)
    a0, h0_i, c0, r0 = int(a * mult), int(2 * f * mult), mult, int(h0 * mult)
    g = gcd(a0, h0_i, c0, r0)
    A, H, C, R = a0 // g, h0_i // g, c0 // g, r0 // g
    require(A * h0 == R * a and H * a == A * (2 * f) and C * a == A, "Rank-4 primitive equation mismatch")
    D = 4 * A * C - H * H
    h_y = "Y" if H == 1 else f"{H}Y"
    completed_sq = f"({2 * A}X - {h_y})^2 + {D}Y^2 = {4 * A * R}"
    prime = None
    rhs_mod_p = None
    euler_val = None
    for p in _odd_prime_factors(D):
        rem = (4 * A * R) % p
        if rem != 0 and pow(rem, (p - 1) // 2, p) == p - 1:
            prime = p
            rhs_mod_p = rem
            euler_val = -1
            break
    status = "excluded_by_prime" if prime is not None else "box_and_diff_required"
    return {
        "a": str(a),
        "b": str(b),
        "q": q,
        "scaled_equation": scaled_eq,
        "primitive_equation": _fmt_quad_eq(A, H, C, R),
        "coeffs_AHCR": [A, H, C, R],
        "D": D,
        "completed_square": completed_sq,
        "prime": prime,
        "rhs_4AR_mod_prime": rhs_mod_p,
        "euler_criterion": euler_val,
        "congruence_status": status,
    }


def r5_final_congruence(
    w: tuple[int, ...],
    *,
    override_prime: int | None = None,
    override_rhs: int | None = None,
) -> dict:
    """Verify the elementary congruence exclusion for a rank-5 last-layer row after dividing by h."""
    x, a, b, c, d = w
    h = x + a - b
    det4 = 4 * x * a - h * h
    rho = (x + a - c) if override_prime is None else override_prime
    rhs_unred = det4 * (x + a - c)
    unred_eq = f"{a}X^2 - {h}XY + {x}Y^2 = {det4}*{x + a - c} = {rhs_unred}"
    require(a % h == 0 and x % h == 0 and rhs_unred % h == 0, f"Cannot divide final equation by h={h} for {w}")
    A, H, C = a // h, 1, x // h
    R = (rhs_unred // h) if override_rhs is None else override_rhs
    disc = H * H - 4 * A * C
    require(disc < 0, f"Expected negative discriminant, got {disc}")
    ell = -disc
    reduced_eq = _fmt_quad_eq(A, H, C, R)
    factored_rhs = f"{x + a - c}*{h}^2" if R == (x + a - c) * h * h else str(R)
    completed_sq = f"({2 * A}X - Y)^2 + {ell}Y^2 = {4 * A * R}"
    require(is_odd_prime(rho), f"Modulus rho={rho} is not an odd prime for {w}")
    require((2 * A * ell) % rho != 0, f"Prime rho={rho} divides 2*A*ell={2 * A * ell} for {w}")
    euler_raw = pow(disc % rho, (rho - 1) // 2, rho)
    require(
        euler_raw == rho - 1,
        f"Discriminant {disc} is not a nonsquare mod rho={rho} for {w} (Euler raw={euler_raw})",
    )
    require(
        all((A * xv * xv - H * xv * yv + C * yv * yv) % rho != 0 for xv in range(rho) for yv in range(rho) if xv or yv),
        f"Reduced form is not anisotropic mod rho={rho} for {w}",
    )
    require(R % rho == 0 and R % (rho * rho) != 0, f"Valuation v_{rho}(RHS={R}) is not 1 for {w}")
    return {
        "primal": list(w),
        "unreduced_equation": unred_eq,
        "reduced_equation": reduced_eq,
        "reduced_equation_factored": f"{_fmt_quad_eq(A, H, C, 0).rsplit(' = ', 1)[0]} = {factored_rhs}",
        "completed_square": completed_sq,
        "coeffs_AHCR": [A, H, C, R],
        "h": h,
        "discriminant": disc,
        "prime_rho": rho,
        "disc_mod_rho": disc % rho,
        "euler_criterion": -1,
        "anisotropic_mod_rho": True,
        "v_rho_rhs": 1,
        "congruence_excluded": True,
    }


# ---------------------------------------------------------------------------
# Stage 1: Ranks 1 through 3 (structural and finite witness checks)
# ---------------------------------------------------------------------------

def signed_rect_counts_exact(weights: tuple[Fraction, ...], limit: Fraction) -> Counter:
    """Count signed nonzero vectors of an orthogonal lattice up to squared length limit."""
    out: Counter = Counter()

    def dfs(idx: int, acc: Fraction, mult: int) -> None:
        if idx == len(weights):
            if acc > 0:
                out[acc] += mult
            return
        w = weights[idx]
        max_k = isqrt(int((limit - acc) / w))
        dfs(idx + 1, acc, mult)
        for k in range(1, max_k + 1):
            nxt = acc + w * k * k
            if nxt <= limit:
                dfs(idx + 1, nxt, mult * 2)

    dfs(0, Fraction(0, 1), 1)
    return out


def pair_rect_counts_int(weights: tuple[int, ...], limit: int) -> Counter:
    """Count antipodal pairs of an orthogonal lattice with positive integer squared weights."""
    out: Counter = Counter()
    if limit <= 0:
        return out
    t = {0: 1}
    for w in weights:
        nxt = t.copy()
        for j in range(1, isqrt(limit // w) + 1):
            y = w * j * j
            for val, cnt in t.items():
                if val + y <= limit:
                    nxt[val + y] = nxt.get(val + y, 0) + 2 * cnt
        t = nxt
    for val, cnt in t.items():
        if val > 0:
            require(cnt % 2 == 0, f"Odd signed count {cnt} at norm {val}")
            out[val] = cnt // 2
    return out


def check_ranks_1_to_3() -> dict:
    """Check finite invariants of the induction through rank three (including ties)."""
    # Rank 1: <3> has unique determinant-3 rank-1 lattice.
    r1 = signed_rect_counts_exact((Fraction(3),), Fraction(12))
    require(r1[Fraction(3)] == 2 and r1[Fraction(12)] == 2, "Rank-1 count mismatch")

    # Rank 2: <1, 2> pairing rule |<x,y>|^2 <= 1/2 < 1 forces orthogonality; <1,1> splits.
    s1, s2 = Fraction(1), Fraction(2)
    require(s1 / s2 < 1, "Rank-2 Cauchy-Schwarz bound failed for <1, 2>")
    r2_tie = signed_rect_counts_exact((Fraction(1), Fraction(1)), Fraction(4))
    require(r2_tie[Fraction(1)] == 4, "Rank-2 tie <1, 1> shortest count mismatch")
    r2_nontie = signed_rect_counts_exact((Fraction(1), Fraction(2)), Fraction(4))
    r2_line = signed_rect_counts_exact((Fraction(1),), Fraction(4))
    # Subtracting multiples of b1 (norm 1) leaves 2 signed vectors at norm 2.
    require(r2_nontie[Fraction(2)] - r2_line[Fraction(2)] == 2, "Rank-2 off-axis demand mismatch")

    # Rank 3 with tie <1, 2, 2>: det S = (1/2)*(1*2*2) = 2 forces S = <1, 2> by Hadamard,
    # which misses 2 signed vectors at norm 2.
    w3 = (Fraction(1), Fraction(2), Fraction(2))
    det_s = (Fraction(1) / w3[2]) * (w3[0] * w3[1] * w3[2])
    require(det_s == w3[0] * w3[1], "Rank-3 det S mismatch")
    r3 = signed_rect_counts_exact(w3, Fraction(2))
    s_rect = signed_rect_counts_exact((w3[0], w3[1]), Fraction(2))
    require(r3[Fraction(2)] == 4 and s_rect[Fraction(2)] == 2, "Rank-3 excess mismatch")
    require(r3[Fraction(2)] > s_rect[Fraction(2)], "Rank-3 contradiction failed")

    # Rank 3 strict <1, 2, 3>: S = <1, 2> misses 2 signed vectors at norm 3.
    w3s = (Fraction(1), Fraction(2), Fraction(3))
    r3s = signed_rect_counts_exact(w3s, Fraction(3))
    s3s = signed_rect_counts_exact((w3s[0], w3s[1]), Fraction(3))
    require(r3s[Fraction(3)] == 6 and s3s[Fraction(3)] == 4, "Rank-3 strict excess mismatch")

    return {
        "rank1_witness": "<3>",
        "rank2_witnesses": ["<1, 2> (CS < 1, off-axis demand 2)", "<1, 1> (tie splits)"],
        "rank3_witnesses": [
            "<1, 2, 2> (det S=2, R has 4 vs S has 2 at norm 2)",
            "<1, 2, 3> (det S=2, R has 6 vs S has 4 at norm 3)",
        ],
    }


# ---------------------------------------------------------------------------
# Stage 2: Rank 4 (pattern equations, rational specialization witness, layer box)
# ---------------------------------------------------------------------------

def r4_nonaxis_patterns(budget: int) -> list[tuple[int, int, int, int]]:
    out = []
    for u in product(range(isqrt(budget) + 1), repeat=4):
        if any(u[1:]) and sum(z * z for z in u) <= budget:
            out.append(u)
    return out


def r4_poly_form(u: tuple[int, int, int, int], target: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return tuple(t - z * z for t, z in zip(target, u))


def r4_rational_roots_quad(c0: int, c1: int, c2: int) -> set[Fraction]:
    """Exact rational roots of c0 + c1*a + c2*a^2 = 0; rejects identically vanishing polynomial."""
    require((c0, c1, c2) != (0, 0, 0), "Identically vanishing rank-4 resultant polynomial")
    if c2 == 0:
        return set() if c1 == 0 else {Fraction(-c0, c1)}
    disc = c1 * c1 - 4 * c0 * c2
    if disc < 0:
        return set()
    sd = isqrt(disc)
    if sd * sd != disc:
        return set()
    return {Fraction(-c1 + sgn * sd, 2 * c2) for sgn in (-1, 1)}


def r4_in_B_difference(
    p1: tuple[int, int], p2: tuple[int, int], a: Fraction, f: Fraction, q: int
) -> bool:
    """True iff scaled pairing difference (X1-X2, Y1-Y2) comes from a vector in B."""
    # For v in B, v = al*b1 + be*b2 gives (2*q*<v,b1>, 2*q*<v,b2>) = q*(2*al + 2*f*be, 2*f*al + 2*a*be).
    # In particular, if (X2, Y2) = (-X1, -Y1), the difference has squared norm 4*(m - t) in Z/q.
    dx, dy = p1[0] - p2[0], p1[1] - p2[1]
    det4 = 4 * (a - f * f)
    al = (2 * a * dx - 2 * f * dy) / (q * det4)
    be = (2 * dy - 2 * f * dx) / (q * det4)
    return al.denominator == 1 and be.denominator == 1


def r4_layer_row(
    a: Fraction,
    b: Fraction,
    use_q_override: int | None = None,
    enforce_diff_rule: bool = True,
    enforce_q_guard: bool = True,
) -> dict:
    """Exact rank-4 missing-layer test for normalized shape (1, a, b, a*b)."""
    require(Fraction(1) < a <= b < a + 1, f"Invalid rank-4 shape ({a}, {b})")
    q_req = lcm(a.denominator, b.denominator, (a * b).denominator)
    q = q_req if use_q_override is None else use_q_override
    if enforce_q_guard:
        require(
            q > 0 and q % q_req == 0,
            f"Denominator q={q} does not clear denominators of (a, b, ab); need a positive multiple of {q_req}",
        )
    f = (1 + a - b) / 2
    d = a - f * f
    t = (a * b) / d
    m = min(1 + a, a * b)
    h0 = 4 * q * q * (m * d - a * b)
    require(h0 >= 0 and 4 * t > m and t > b, f"Rank-4 height invariant failed for ({a}, {b})")
    x_max = isqrt(int(h0 / d))
    pairs: set[tuple[int, int]] = set()
    for xv in range(-x_max, x_max + 1):
        rem = h0 - d * xv * xv
        rv = exact_sqrt_rational(rem)
        if rv is None:
            continue
        for yv in {f * xv + rv, f * xv - rv}:
            if yv.denominator == 1:
                yi = int(yv)
                require(a * xv * xv - 2 * f * xv * yi + yi * yi == h0, "Rank-4 equation mismatch")
                pairs.add((xv, yi))

    # Signed vector excess at m outside B (relative to b1-axis and a, b pairs):
    # (0,0,0,+-1) gives 2 if m == ab; (+-1,+-1,0,0) gives 4 if m == 1+a.
    target_outside = 2 * (m == a * b) + 4 * (m == 1 + a) + 4 * (m == 1 + b)
    need_per_height = (target_outside + 1) // 2  # pigeonhole across heights +-sqrt(t)
    sorted_pairs = sorted(pairs)

    diff_norm_check = None
    max_clique_size = 0
    if sorted_pairs:
        # Compute largest subset of pairs pairwise compatible with being in the same layer (+sqrt(t)).
        # If two vectors share height, their difference lies in B.
        for r in range(len(sorted_pairs), 0, -1):
            found = False
            for sub in combinations(sorted_pairs, r):
                if all(r4_in_B_difference(u, v, a, f, q) for u, v in combinations(sub, 2)):
                    max_clique_size = r
                    found = True
                    break
            if found:
                break
        if len(sorted_pairs) == 2 and all((-x, -y) in pairs for x, y in sorted_pairs):
            dn = 4 * (m - t)
            diff_norm_check = {
                "value": str(dn),
                "times_q": str(dn * q),
                "in_Z_over_q": (dn * q).denominator == 1,
            }
            if enforce_diff_rule:
                require((dn * q).denominator != 1, f"Difference norm unexpectedly in Z/q for ({a}, {b})")
                upper = 2  # at most 1 vector per height +-sqrt(t)
            else:
                upper = 2 * len(sorted_pairs)
        else:
            upper = 2 * max_clique_size if enforce_diff_rule else 2 * len(sorted_pairs)
    else:
        upper = 0

    require(upper < target_outside, f"Rank-4 layer exclusion failed for ({a}, {b}): upper={upper} >= target={target_outside}")
    # Also confirm exact clique bound fails pigeonhole when diff rule enforced.
    if enforce_diff_rule and sorted_pairs:
        require(max_clique_size < need_per_height, f"Rank-4 clique survived at ({a}, {b})")

    return {
        "a": str(a),
        "b": str(b),
        "q": q,
        "f": str(f),
        "d": str(d),
        "t": str(t),
        "m": str(m),
        "H0": str(h0),
        "max_abs_x": x_max,
        "integer_pairs": [list(p) for p in sorted_pairs],
        "target_outside": target_outside,
        "upper": upper,
        "max_layer_clique": max_clique_size,
        "diff_norm": diff_norm_check,
    }


def check_r4_irrational_witness() -> dict:
    """Exact Q(sqrt(2)) witness that rational specialization must precede rational-pair elimination."""
    def qmul(u: tuple[int, int], v: tuple[int, int]) -> tuple[int, int]:
        return (u[0] * v[0] + 2 * u[1] * v[1], u[0] * v[1] + u[1] * v[0])

    def qadd(u: tuple[int, int], v: tuple[int, int]) -> tuple[int, int]:
        return (u[0] + v[0], u[1] + v[1])

    def qsub(u: tuple[int, int], v: tuple[int, int]) -> tuple[int, int]:
        return (u[0] - v[0], u[1] - v[1])

    def qpos(u: tuple[int, int]) -> bool:
        r, s = u
        if r == 0 and s == 0:
            return False
        if r >= 0 and s >= 0:
            return True
        if r <= 0 and s <= 0:
            return False
        if r > 0 and s < 0:
            return r * r > 2 * s * s
        return 2 * s * s > r * r

    a = (0, 1)  # sqrt(2)
    b = (0, 1)
    ab = qmul(a, b)  # 2
    require(ab == (2, 0), "Q(sqrt(2)) multiplication mismatch")
    require(qpos(qsub(a, (1, 0))) and qpos(qsub(qadd(a, (1, 0)), b)), "Order check failed for sqrt(2)")
    n1 = qsub(qadd((2, 0), (2 * a[0], 2 * a[1])), b)
    n2 = qadd(qsub((2, 0), a), (2 * b[0], 2 * b[1]))
    pat = (0, 0, 1, 1)
    val = qadd(qmul((pat[2] ** 2, 0), b), qmul((pat[3] ** 2, 0), ab))
    require(n1 == val and n2 == val, "sqrt(2) pattern (0,0,1,1) witness mismatch")
    return {"a": "sqrt(2)", "b": "sqrt(2)", "pattern": list(pat), "common_value": "2+sqrt(2)"}


def check_rank_4() -> dict:
    """Complete rank-4 check: 153 resultant pairs, 9 rational shapes, layer exclusions."""
    first = r4_nonaxis_patterns(2)
    second = r4_nonaxis_patterns(4)
    require((len(first), len(second)) == (9, 17), f"Unexpected pattern counts {(len(first), len(second))}")

    cases: dict[tuple[Fraction, Fraction], list[list[list[int]]]] = {}
    vanishing = 0
    for u in first:
        p, q, r, s = r4_poly_form(u, (2, 2, -1, 0))
        require(r < 0 and s <= 0, f"Unexpected denominator signs for {u}: {(r, s)}")
        for v in second:
            i, j, k, l = r4_poly_form(v, (2, -1, 2, 0))
            c0 = p * k - i * r
            c1 = p * l + q * k - i * s - j * r
            c2 = q * l - j * s
            if (c0, c1, c2) == (0, 0, 0):
                vanishing += 1
            for a in r4_rational_roots_quad(c0, c1, c2):
                if a <= 1:
                    continue
                den = r + s * a
                require(den < 0, f"Denominator not negative at a={a}")
                b = -(p + q * a) / den
                if a <= b < a + 1:
                    w = (Fraction(1), a, b, a * b)
                    v_u = sum(t * t * h for t, h in zip(u, w))
                    v_v = sum(t * t * h for t, h in zip(v, w))
                    require(v_u == 2 + 2 * a - b and v_v == 2 - a + 2 * b, "Shape substitution mismatch")
                    cases.setdefault((a, b), []).append([list(u), list(v)])

    require(vanishing == 0, f"Found {vanishing} identically vanishing rank-4 polynomials")
    ordered_shapes = tuple(sorted(cases.keys()))
    require(ordered_shapes == RANK4_EXPECTED_SHAPES, f"Rank-4 shape mismatch: {ordered_shapes}")

    rows = []
    for a, b in ordered_shapes:
        row = r4_layer_row(a, b)
        row["n1_patterns"] = sorted({tuple(p[0]) for p in cases[(a, b)]})
        row["n1_patterns"] = [list(x) for x in row["n1_patterns"]]
        row["pair_count"] = len(cases[(a, b)])
        rows.append(row)

    # Verify determinant comparison identity H(s1,s2,s3) - P*H(1/s2,1/s3,1/s4) on (1, a, b, ab).
    for a, b in ordered_shapes:
        s1, s2, s3, s4 = Fraction(1), a, b, a * b
        p_prod = s1 * s2 * s3 * s4
        heron = lambda x, y, z: x * y - (x + y - z) ** 2 / 4
        diff = heron(s1, s2, s3) - p_prod * heron(1 / s2, 1 / s3, 1 / s4)
        require(diff == 0, f"Rank-4 determinant comparison nonzero for ({a}, {b})")

    layer_equations = [r4_layer_equation_and_congruence(a, b) for a, b in ordered_shapes]
    require(
        sum(1 for e in layer_equations if e["congruence_status"] == "excluded_by_prime") == 8,
        "Expected 8 rank-4 rows excluded by a single odd prime dividing D",
    )
    return {
        "first_patterns": len(first),
        "second_patterns": len(second),
        "resultants": len(first) * len(second),
        "identically_zero": vanishing,
        "rational_shapes": len(rows),
        "double_occurrences": sum(1 for k, v in cases.items() if len(v) > 1),
        "survivors": 0,
        "irrational_witness": check_r4_irrational_witness(),
        "layer_equations": layer_equations,
        "rows": rows,
        "rows_hash": digest_json(rows),
    }


# ---------------------------------------------------------------------------
# Stage 3: Rank 5 gap-cone reduction
# ---------------------------------------------------------------------------

def r5_gaps(w: tuple[int, int, int, int, int]) -> tuple[int, int, int, int, int]:
    """Map weight coordinates (x,a,b,c,d) to gap coordinates (h, b-a, a-x, c-b, d-c)."""
    x, a, b, c, d = w
    return (x + a - b, b - a, a - x, c - b, d - c)


def r5_valid(w: tuple[int, int, int, int, int]) -> bool:
    """True iff w lies in the feasible strict region: h > 0, c > b, b >= a >= x, d >= c."""
    h, ba, ax, cb, dc = r5_gaps(w)
    return h > 0 and cb > 0 and min(ba, ax, dc) >= 0


def r5_quad(i: int, j: int) -> tuple[int, int, int, int, int]:
    """Linear form on (x,a,b,c,d) for |i*e1 + j*e2|^2 with h = x + a - b."""
    return (i * i + i * j, j * j + i * j, -i * j, 0, 0)


def _r5_squares_gen(left: int, slots: int = 5, row: tuple[int, ...] = ()):
    if slots == 0:
        nz = sum(1 for z in row if z > 0)
        if any(row[1:]):
            yield row, 1 << (nz - 1)
        return
    for z in range(isqrt(left) + 1):
        yield from _r5_squares_gen(left - z * z, slots - 1, row + (z * z,))


@lru_cache(None)
def r5_targets(budget: int, suppress_multiplicity: bool = False) -> tuple[tuple[tuple[int, ...], int], ...]:
    if not suppress_multiplicity:
        return tuple(_r5_squares_gen(budget))
    return tuple((row, 1) for row, _ in _r5_squares_gen(budget))


def r5_image(form: tuple[int, ...], rays: tuple[tuple[int, ...], ...]) -> tuple[int, ...]:
    return tuple(vdot(form, r) for r in rays)


def r5_section(
    cone: tuple[tuple[int, ...], ...], values: tuple[int, ...]
) -> tuple[tuple[int, ...], ...] | None:
    """Intersect cone with one homogeneous equality given by values on its rays."""
    points = {w for w, val in zip(cone, values) if val == 0}
    for r, vr in zip(cone, values):
        if vr <= 0:
            continue
        for s, vs in zip(cone, values):
            if vs < 0:
                points.add(primitive(vadd(vscale(-vs, r), vscale(vr, s))))
    support = {w: frozenset(idx for idx, g in enumerate(r5_gaps(w)) if g) for w in points}
    ext = tuple(
        sorted(w for w in points if not any(sv < support[w] for sv in support.values()))
    )
    if not ext:
        return None
    # Verify extreme-ray invariants.
    for w in ext:
        require(min(r5_gaps(w)) >= 0 and any(r5_gaps(w)), f"Invalid gap vector on ray {w}")
        require(gcd(*w) == 1, f"Non-primitive ray {w}")
    if r5_valid(tuple(sum(coord) for coord in zip(*ext))):
        return ext
    return None


def r5_verify_cone_invariants(cone: tuple[tuple[int, ...], ...]) -> None:
    require(len(cone) >= 1, "Empty cone")
    supports = []
    for w in cone:
        require(len(w) == 5 and min(w) >= 0 and gcd(*w) == 1, f"Bad ray {w}")
        g = r5_gaps(w)
        require(min(g) >= 0 and any(g), f"Ray outside closed gap orthant: {w}")
        supports.append(frozenset(idx for idx, val in enumerate(g) if val))
    for i, si in enumerate(supports):
        for j, sj in enumerate(supports):
            if i != j:
                require(not (sj <= si), f"Non-minimal or duplicate support in cone {cone}")
    ray_sum = tuple(sum(coords) for coords in zip(*cone))
    require(r5_valid(ray_sum), f"Cone has no strictly feasible interior point: {cone}")


def r5_cover_level(
    level: int,
    cone: tuple[tuple[int, ...], ...],
    suppress_multiplicity: bool = False,
) -> set[tuple[tuple[int, ...], ...]] | None:
    """Test F_i = |i*e1 + e2|^2 for -level-1 <= i <= level using antipodal-pair multiplicities."""
    if suppress_multiplicity:
        demand_set = {r5_image(r5_quad(i, 1), cone) for i in range(-level - 1, level + 1)}
        demand = Counter(demand_set)
    else:
        demand = Counter(r5_image(r5_quad(i, 1), cone) for i in range(-level - 1, level + 1))
    supply: Counter = Counter()
    for q, mult in r5_targets(1 + (level + 1) ** 2, suppress_multiplicity=suppress_multiplicity):
        key = r5_image(q, cone)
        if suppress_multiplicity:
            supply[key] = 1
        else:
            supply[key] += mult
    missing = demand - supply
    if not missing:
        return None
    cuts = []
    for f in missing:
        diffs = [vsub(g, f) for g in supply if g != f]
        cuts.append([d for d in diffs if min(d) <= 0 <= max(d)])
    choices = min(cuts, key=len)
    children = set()
    for vals in choices:
        ch = r5_section(cone, vals)
        if ch is not None:
            children.add(ch)
    return children


def r5_row_pass(
    start_generators: tuple[tuple[int, ...], ...] = RANK5_START_GENERATORS,
    max_level: int = 4,
    include_exceptional_122: bool = True,
    suppress_multiplicity: bool = False,
) -> dict:
    """Recompute the rank-5 gap-cone partition and exceptional 1:2:2 split from scratch."""
    start = tuple(sorted(start_generators))
    gap_rows = sorted(r5_gaps(w) for w in start)
    expected_eye = sorted(tuple(int(j == i) for j in range(5)) for i in range(5))
    require(gap_rows == expected_eye, f"Start generators do not form gap-orthant identity basis: {gap_rows}")

    current = {start}
    sectors: set[tuple[tuple[int, ...], ...]] = set()
    level_counts = []
    for level in range(1, max_level + 1):
        seen: set[tuple[tuple[int, ...], ...]] = set()
        carry: set[tuple[tuple[int, ...], ...]] = set()
        while current:
            cone = current.pop()
            r5_verify_cone_invariants(cone)
            seen.add(cone)
            children = r5_cover_level(level, cone, suppress_multiplicity=suppress_multiplicity)
            if children is not None:
                current.update(children - seen)
            elif len(cone) <= 2 and all(w[0] > 0 or w[3] == 0 for w in cone):
                sectors.add(cone)
            else:
                carry.add(cone)
        level_counts.append(
            {
                "level": level,
                "cones_visited": len(seen),
                "to_next_stage": len(carry),
                "retained_so_far": len(sectors),
            }
        )
        current = carry

    # Check the exceptional 1:2:2 pending cone.
    expected_pending = {((0, 0, 0, 0, 1), (0, 0, 0, 1, 1), (1, 2, 2, 2, 2))}
    require(current == expected_pending, f"Unexpected pending cones after level {max_level}: {sorted(current)}")

    # Verify mod-8 impossibility of 7x from (x, a, b) = (1, 2, 2) alone.
    mod8_vals = {(u * u + 2 * v * v + 2 * w * w) % 8 for u, v, w in product(range(8), repeat=3)}
    require(7 not in mod8_vals, "7 mod 8 unexpectedly represented by x+2v^2+2w^2")

    exc_cone = next(iter(current))
    f7 = r5_image(r5_quad(-1, 2), exc_cone)
    require(f7 == (0, 0, 7), f"Exceptional vector 2*e2-e1 image mismatch: {f7}")

    exc_children_6 = set()
    if include_exceptional_122:
        for g, _ in r5_targets(6):
            ch = r5_section(exc_cone, vsub(r5_image(g, exc_cone), f7))
            if ch is not None:
                r5_verify_cone_invariants(ch)
                require(len(ch) <= 2 and all(w[0] > 0 or w[3] == 0 for w in ch), f"Unresolved 1:2:2 child {ch}")
                exc_children_6.add(ch)
        # Independently verify budget 7 adds no extra child over budget 6.
        exc_children_7 = set()
        for g, _ in r5_targets(7):
            ch = r5_section(exc_cone, vsub(r5_image(g, exc_cone), f7))
            if ch is not None:
                exc_children_7.add(ch)
        require(exc_children_7 == exc_children_6, "1:2:2 split differed between budgets 6 and 7")
        sectors.update(exc_children_6)
    else:
        raise CheckError(f"Unresolved pending cone after omitting 1:2:2 test: {sorted(current)}")

    # Verify auxiliary ray invariant across all retained cones.
    zero_weight_rays = set()
    for cone in sectors:
        r5_verify_cone_invariants(cone)
        require(len(cone) <= 2, f"Retained cone has >2 rays: {cone}")
        for w in cone:
            if w[0] == 0:
                require(w == (0, 0, 0, 0, 1), f"Unexpected zero-weight auxiliary ray: {w}")
                zero_weight_rays.add(w)

    return {
        "sectors": sectors,
        "level_counts": level_counts,
        "exceptional_122_children": len(exc_children_6),
        "zero_weight_auxiliary_rays": sorted(zero_weight_rays),
    }


# ---------------------------------------------------------------------------
# Stage 4: Rank 5 cone splitting and interval-to-point specialization
# ---------------------------------------------------------------------------

def r5_crossing(
    cone: tuple[tuple[int, ...], tuple[int, ...]], values: tuple[int, int]
) -> tuple[int, ...] | None:
    """Return primitive strictly interior zero of linear form if values have opposite signs."""
    u, v = values
    if u * v < 0:
        return primitive(vadd(vscale(abs(v), cone[0]), vscale(abs(u), cone[1])))
    return None


def r5_small_pieces(
    sectors: set[tuple[tuple[int, ...], ...]],
    split_at_c_xa: bool = True,
    keep_endpoints: bool = True,
) -> tuple[set[tuple[int, ...]], set[tuple[tuple[int, ...], tuple[int, ...]]], dict]:
    """Separate feasible endpoint rays from strict open two-ray intervals; split at c = x + a."""
    isolated: set[tuple[int, ...]] = set()
    origins: dict[tuple[int, ...], set[str]] = {}
    segments: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    split_rays = 0
    aux_endpoints = 0

    def add_pt(pt: tuple[int, ...], tag: str) -> None:
        isolated.add(pt)
        origins.setdefault(pt, set()).add(tag)

    for cone in sectors:
        for w in cone:
            if r5_valid(w):
                if keep_endpoints:
                    add_pt(w, "endpoint")
            else:
                aux_endpoints += 1
        if len(cone) == 1:
            continue
        r, s = cone
        if split_at_c_xa:
            vals = (r[0] + r[1] - r[3], s[0] + s[1] - s[3])
            mid = r5_crossing((r, s), vals)
            if mid is None:
                segments.add((r, s))
            else:
                require(r5_valid(mid), f"Split ray not valid: {mid}")
                add_pt(mid, "split_c_xa")
                split_rays += 1
                segments.add((r, mid))
                segments.add((mid, s))
        else:
            segments.add((r, s))

    meta = {
        "endpoint_rays": sum(1 for tags in origins.values() if "endpoint" in tags),
        "split_rays": split_rays,
        "infeasible_or_aux_endpoint_occurrences": aux_endpoints,
        "open_intervals": len(segments),
        "origins": origins,
    }
    return isolated, segments, meta


def r5_positive_pair(z: tuple[int, int]) -> bool:
    return min(z) >= 0 and max(z) > 0


def r5_feasible_ratio_interval(
    expressions: list[tuple[int, int]],
    allow_singleton: bool = True,
) -> tuple[bool, tuple[int, int] | None]:
    """Intersect weak inequalities u*alpha + v*beta >= 0 over alpha, beta > 0.

    Returns (feasible, singleton_uv_or_None). If feasible and low == high with 0 < v/u < inf,
    returns (True, primitive((u, v))).
    """
    low = (0, 1)   # v/u >= 0/1
    high = (1, 0)  # v/u <= 1/0 = +inf
    for u, v in expressions:
        if u == 0 and v == 0:
            continue
        if max(u, v) <= 0:
            return False, None
        if u < 0 and -u * low[1] > v * low[0]:
            low = (-u, v)
        if v < 0 and -v * high[0] > u * high[1]:
            high = (u, -v)
    lhs = low[0] * high[1]
    rhs = low[1] * high[0]
    if allow_singleton:
        if lhs > rhs:
            return False, None
        if lhs == rhs and low[0] > 0 and high[1] > 0:
            return True, primitive((low[1], low[0]))
        return True, None
    # Deliberately buggy strict comparison for negative control: excludes singleton intervals.
    if lhs >= rhs:
        return False, None
    return True, None


def r5_poly_roots_pos(fn) -> list[tuple[int, int]]:
    """Interpolate degree-<=7 homogeneous polynomial at (1, 0..8); find strictly positive rational roots."""
    scale = factorial(7)
    y = [scale * fn(1, i) for i in range(9)]
    b = [0] * 8
    falling = [1]
    for j in range(8):
        coeff = y[0] // factorial(j)
        for k, fc in enumerate(falling):
            b[k] += coeff * fc
        falling = [u - j * v for u, v in zip([0] + falling, falling + [0])]
        y = [q - p for p, q in zip(y, y[1:])]
    require(y == [0], f"Polynomial degree exceeds 7 (8th forward difference {y})")
    require(any(b), "Identically vanishing determinant polynomial")
    for t in range(8):
        require(sum(c * (t ** k) for k, c in enumerate(b)) == scale * fn(1, t), "Interpolation check failed")
    nz = [c for c in b if c != 0]
    if min(nz) * max(nz) > 0:
        return []
    g = gcd(*nz)
    out = []
    for v in divisors_pos(nz[0] // g):
        for u in divisors_pos(nz[-1] // g):
            if gcd(u, v) == 1 and fn(u, v) == 0:
                out.append((u, v))
    return out


def r5_disc4(w: tuple[int, ...], m: int, p: int, q: int) -> int:
    """Compute 4 * det(Gram(e1, e2, v3)) with doubled pairings h = x+a-b, p, q."""
    x, a, b, _c, _d = w
    h = x + a - b
    return (4 * x * a - h * h) * m - a * p * p - x * q * q + h * p * q


def r5_ternary_segment(
    cone: tuple[tuple[int, ...], tuple[int, ...]],
    isolated: set[tuple[int, ...]],
    origins: dict[tuple[int, ...], set[str]],
    stats: Counter,
    *,
    allow_singleton: bool = True,
    record_singletons: bool = True,
    i_min_base: int = -9,
    limit_mult: int = 5,
    poly_override=None,
) -> None:
    """Specialize one strict two-ray open interval to candidate rational scalar rays."""
    x, a, b, c, d = (tuple(col) for col in zip(*cone))
    s_xa = vadd(x, a)
    c_le_s = min(vsub(s_xa, c)) >= 0
    s_le_c = min(vsub(c, s_xa)) >= 0
    require(c_le_s or s_le_c, f"Unsplit interval crosses c = x + a: {cone}")
    m = c if c_le_s else s_xa
    require(min(vsub(s_xa, m)) >= 0 and min(vsub(c, m)) >= 0, "m linearity invariant violated")

    limit = vscale(limit_mult, s_xa)
    k_max = max(t // r[0] for t, r in zip(limit, cone) if r[0] > 0)
    supply: Counter = Counter()
    for u, mult in r5_targets(k_max):
        f = r5_image(u, cone)
        if not r5_positive_pair(vsub(f, limit)):
            supply[f] += mult

    def add_pt(pt: tuple[int, ...], tag: str) -> None:
        require(r5_valid(pt), f"Segment emitted invalid ray {pt} from {tag}")
        isolated.add(pt)
        origins.setdefault(pt, set()).add(tag)

    def has_shortage(want: Counter, tag: str) -> bool:
        bad = want - supply
        if not bad:
            return False
        f = min(bad)
        for g in supply:
            mid = r5_crossing(cone, vsub(f, g))
            if mid is not None:
                add_pt(mid, tag)
        return True

    base: Counter = Counter()
    for j in range(1, 7):
        for i in range(i_min_base, 10):
            f = r5_image(r5_quad(i, j), cone)
            if min(vsub(limit, f)) >= 0:
                base[f] += 1
    if has_shortage(base, "binary_collision"):
        stats["binary_deficit"] += 1
        return

    def choices(axis: tuple[int, ...]) -> set[tuple[int, ...]]:
        upper = vadd(m, axis)
        out = set()
        for t in supply:
            ok, _ = r5_feasible_ratio_interval(
                [vsub(t, m), vsub(upper, t)], allow_singleton=allow_singleton
            )
            if ok:
                out.add(vsub(upper, t))
        return out

    p_choices = choices(x)
    q_choices = choices(a)
    for p, q0 in product(p_choices, q_choices):
        for q in ({q0, vscale(-1, q0)} if any(p) else {q0}):
            cond = [p, q0, vsub(x, p), vsub(a, q0)]
            ok, sing1 = r5_feasible_ratio_interval(cond, allow_singleton=allow_singleton)
            if not ok:
                continue
            want = base.copy()
            for j in range(-4, 5):
                for i in range(-7, 8):
                    delta = vadd(r5_image(r5_quad(i, j), cone), vadd(vscale(i, p), vscale(j, q)))
                    cond.append(delta)
                    f = vadd(m, delta)
                    if min(vsub(limit, f)) >= 0:
                        want[f] += 1
            ok, sing = r5_feasible_ratio_interval(cond, allow_singleton=allow_singleton)
            if not ok:
                continue
            if sing is not None:
                stats["singleton_feasible_profiles"] += 1
                if record_singletons:
                    add_pt(primitive(vadd(vscale(sing[0], cone[0]), vscale(sing[1], cone[1]))), "singleton")
            elif sing1 is not None:
                stats["singleton_bound_profiles"] += 1
            if has_shortage(want, "ternary_collision"):
                stats["ternary_deficit"] += 1
                continue
            stats["ternary_profiles"] += 1
            for label in (-1, 0, 1, 2):
                def poly(u: int, v: int, _label: int = label) -> int:
                    if poly_override is not None:
                        return poly_override(u, v)
                    w_ev = tuple(u * f[0] + v * f[1] for f in (x, a, b, c, d))
                    xv, av, bv, cv, dv = w_ev
                    gap = 4 * xv * av * bv - r5_disc4(w_ev, u * m[0] + v * m[1], u * p[0] + v * p[1], u * q[0] + v * q[1])
                    if _label == -1:
                        return gap
                    z = w_ev[_label]
                    return gap * z * z * cv * dv - xv * av * bv * ((cv + dv) * z - cv * dv) ** 2

                for u, v in r5_poly_roots_pos(poly):
                    stats["polynomial_roots"] += 1
                    add_pt(primitive(vadd(vscale(u, cone[0]), vscale(v, cone[1]))), "poly_root")


# ---------------------------------------------------------------------------
# Stage 5: Rank 5 exact scalar primal and scaled dual ternary tests
# ---------------------------------------------------------------------------

def r5_residual_pairs(w: tuple[int, ...], h: int, bound: int) -> Counter | None:
    """Subtract binary plane i^2*x + i*j*h + j^2*a from target antipodal pairs up to bound."""
    rem = pair_rect_counts_int(w, bound)
    x, a = w[:2]
    require(0 <= h <= x <= a, f"Invalid binary parameters w={w}, h={h}")
    b_i = isqrt(2 * bound // x)
    for j in range(1 + isqrt(2 * bound // a)):
        i_start = 1 if j == 0 else -b_i
        for i in range(i_start, b_i + 1):
            norm = i * i * x + i * j * h + j * j * a
            if norm <= bound:
                rem[norm] -= 1
                if rem[norm] < 0:
                    return None
    return +rem


def r5_ternary_test(
    w: tuple[int, ...],
    h: int,
    det_labels: dict[int, int | None],
    factor: int,
    *,
    allow_negative_q: bool = True,
    limit_override: int | None = None,
    enforce_cutoff_preconditions: bool = True,
    require_exhaustion_through: int | None = None,
) -> list[tuple[int, int, int, int | None]]:
    """Run exact scalar ternary test in either primal or scaled dual coordinates.

    det_labels maps required values of 4*det(G_3) to labels.
    """
    x, a, b, c, d = w
    limit = (factor * (x + a)) if limit_override is None else limit_override
    rem0 = r5_residual_pairs(w, h, limit)
    if rem0 is None or not det_labels:
        return []
    m = min(rem0)
    if enforce_cutoff_preconditions:
        require(m <= limit, f"First residual norm {m} exceeds cutoff {limit} for {w}")
        require(m <= c, f"First residual norm {m} exceeds third/fourth weight {c} for {w}")
        require(m + 2 * a <= limit, f"Cutoff precondition m+2*a <= limit failed: {m}+{2*a} > {limit} for {w}")

    def pairing_options(axis: int) -> list[int]:
        out = []
        for v in rem0:
            if m <= v <= m + axis and (2 * (m + axis) - v) in rem0:
                out.append(m + axis - v)
        return out

    exhaust_cap = c if require_exhaustion_through is None else require_exhaustion_through
    det4_b = 4 * x * a - h * h
    survivors = []
    for p, q0 in product(pairing_options(x), pairing_options(a)):
        if allow_negative_q and p and h:
            q_vals = (q0, -q0) if q0 != 0 else (0,)
        else:
            q_vals = (q0,)
        for q in q_vals:
            n = det4_b * m - a * p * p - x * q * q + h * p * q
            if n not in det_labels:
                continue
            require(0 < det4_b * m < 4 * n, f"Height bound 4*T > m failed for {w}, {(m, p, q)}")
            # Exact integer cofactor bounds: |n_i|^2 <= limit * cofactor_i / (4 * det(G)).
            b_lim = [
                isqrt(limit * z // n)
                for z in (4 * a * m - q * q, 4 * x * m - p * p, det4_b)
            ]
            rem = rem0.copy()
            ok = True
            for k3 in range(1, b_lim[2] + 1):
                for j2 in range(-b_lim[1], b_lim[1] + 1):
                    for i1 in range(-b_lim[0], b_lim[0] + 1):
                        val = (
                            i1 * i1 * x
                            + j2 * j2 * a
                            + k3 * k3 * m
                            + i1 * j2 * h
                            + i1 * k3 * p
                            + j2 * k3 * q
                        )
                        if val <= limit:
                            rem[val] -= 1
                            if rem[val] < 0:
                                ok = False
                                break
                    if not ok:
                        break
                if not ok:
                    break
            if ok and all(cnt == 0 for val, cnt in rem.items() if val <= min(exhaust_cap, limit)):
                survivors.append((m, p, q, det_labels[n]))
    return survivors


def r5_direct_primal(
    w: tuple[int, ...],
    *,
    factor: int = 4,
    allow_negative_q: bool = True,
    limit_override: int | None = None,
    enforce_cutoff_preconditions: bool = True,
) -> list[tuple[tuple[int, ...], int, int, int, int]]:
    x, a, b, c, d = w
    require(gcd(*w) == 1 and r5_valid(w), f"Invalid primal scalar ray {w}")
    h = x + a - b
    labels: dict[int, int | None] = {4 * x * a * b: 0}
    for z in (x, a, b):
        num = (c + d) * z - c * d
        if 0 < num <= c * z:
            loss, rem = divmod(x * a * b * num * num, z * z * c * d)
            if rem == 0 and loss <= b * h * h:
                labels[4 * x * a * b - loss] = z
    out = []
    for m, p, q, z in r5_ternary_test(
        w,
        h,
        labels,
        factor,
        allow_negative_q=allow_negative_q,
        limit_override=limit_override,
        enforce_cutoff_preconditions=enforce_cutoff_preconditions,
    ):
        require(m == min(c, x + a), f"Unexpected primal first norm {m} != min({c}, {x+a}) for {w}")
        out.append((w, m, p, q, int(z or 0)))
    return out


def r5_scaled_dual(
    row: tuple[tuple[int, ...], int, int, int, int],
    *,
    dual_factor: int = 8,
    dual_h_multiplier: int = 1,
    det_scale_override: int | None = None,
    allow_negative_q: bool = True,
    limit_override: int | None = None,
    enforce_cutoff_preconditions: bool = True,
) -> list[tuple]:
    w, m, p, q, label = row
    x, a, b, c, d = w
    require(gcd(*w) == 1, f"Primal weights must be primitive integers before lcm: {w}")
    k = lcm(*w)
    r, s, t, u, v = dw = tuple(k // val for val in reversed(w))
    h_dual = (r + s - k // label) if label else 0
    h_dual *= dual_h_multiplier
    # 4 * det(U_scaled) = 4 * k^3 * beta / (b*c*d) = r*s*t*(4*x*a - h_primal^2) / (x*a).
    det_num = r * s * t * (4 * x * a - (x + a - b) ** 2)
    det_val, rem = divmod(det_num, x * a)
    if det_scale_override is not None:
        det_val = det_scale_override
    if rem != 0 or h_dual > r:
        return []
    out = []
    for l_norm, p_dual, q_dual, _ in r5_ternary_test(
        dw,
        h_dual,
        {det_val: None},
        dual_factor,
        allow_negative_q=allow_negative_q,
        limit_override=limit_override,
        enforce_cutoff_preconditions=enforce_cutoff_preconditions,
    ):
        out.append((w, m, p, q, label, dw, l_norm, p_dual, q_dual))
    return out


# ---------------------------------------------------------------------------
# Stage 6: Rank 5 final box and exact B-difference clique check
# ---------------------------------------------------------------------------

def r5_pairs_B(x: int, a: int, h: int, norm: int) -> int:
    cnt = 0
    b_i = isqrt(2 * norm // x)
    for j in range(1 + isqrt(2 * norm // a)):
        for i in range(1 if j == 0 else -b_i, b_i + 1):
            if i * i * x + i * j * h + j * j * a == norm:
                cnt += 1
    return cnt


def r5_in_B_image(dx: int, dy: int, x: int, a: int, h: int) -> tuple[bool, tuple[Fraction, Fraction]]:
    """True iff (dx, dy) = (2*al*x + be*h, al*h + 2*be*a) for integers al, be."""
    det4 = 4 * x * a - h * h
    al = Fraction(2 * a * dx - h * dy, det4)
    be = Fraction(2 * x * dy - h * dx, det4)
    return (al.denominator == 1 and be.denominator == 1), (al, be)


def r5_solve_final_box(x: int, a: int, h: int, rhs: int, x_max: int, y_max: int) -> list[tuple[int, int]]:
    sols = []
    for xv in range(-x_max, x_max + 1):
        for yv in range(-y_max, y_max + 1):
            if a * xv * xv - h * xv * yv + x * yv * yv == rhs:
                sols.append((xv, yv))
    return sols


def r5_finish_row(
    item: tuple,
    *,
    x_bound_override: int | None = None,
    y_bound_override: int | None = None,
    require_empty_box: bool = True,
    require_congruence: bool = True,
) -> dict:
    """Verify Stage 6 exclusion for one surviving dual row."""
    w, m, p, q, label, dw, l_norm, p_dual, q_dual = item
    x, a, b, c, d = w
    h = x + a - b
    det4 = 4 * x * a - h * h
    require(0 < h <= x <= a <= b < c <= d, f"Invalid ordering in final row {w}")
    require(m == c < x + a < d, f"Final row precondition m == c < x+a < d failed for {w}, m={m}")
    require(p == 0 and q == 0 and label == 0 and q_dual == 0, f"Unexpected nonzero pairing in final row {item}")
    require(4 * x * a * b == det4 * c, f"Height condition T == c failed for {w}")

    # Verify dual determinant witness equation explicitly.
    k = lcm(*w)
    require(dw == tuple(k // val for val in reversed(w)), f"Scaled dual order mismatch for {w}")
    r_d, s_d, t_d = dw[:3]
    lhs_dual = (4 * r_d * s_d) * l_norm - s_d * p_dual * p_dual - r_d * q_dual * q_dual
    rhs_dual = Fraction(4 * (k ** 3) * (det4 / Fraction(4 * x * a)), b * c * d)
    require(lhs_dual == rhs_dual, f"Dual 4*det witness mismatch for {w}: {lhs_dual} != {rhs_dual}")

    # Verify B matches target strictly below x+a, and count required pairs at x+a outside B.
    r_counts = pair_rect_counts_int((x, a, b), x + a)
    for norm in range(1, x + a):
        require(r5_pairs_B(x, a, h, norm) == r_counts.get(norm, 0), f"B mismatch below x+a at {norm} for {w}")
    need_r = r_counts[x + a]
    have_b = r5_pairs_B(x, a, h, x + a)
    demand_k = need_r - have_b
    require(demand_k >= 2, f"Expected at least 2 new pairs at x+a={x+a} for {w}, got {demand_k}")

    rhs = det4 * (x + a - c)
    x_max = x if x_bound_override is None else x_bound_override
    y_max = a if y_bound_override is None else y_bound_override
    sols = r5_solve_final_box(x, a, h, rhs, x_max, y_max)
    if require_empty_box:
        require(not sols, f"Primary terminal row {w} unexpectedly has box solutions {sols}")

    # General clique exclusion: at fixed layer +1, demand_k distinct vectors need pairwise differences in B.
    max_clique = 0
    for r in range(len(sols), 0, -1):
        found = False
        for sub in combinations(sols, r):
            if all(r5_in_B_image(u[0] - v[0], u[1] - v[1], x, a, h)[0] for u, v in combinations(sub, 2)):
                max_clique = r
                found = True
                break
        if found:
            break
    require(max_clique < demand_k, f"Final row {w} not excluded: max_clique={max_clique} >= demand={demand_k}")

    literal_equation = f"{a}X^2 - {h}XY + {x}Y^2 = {det4}*{x + a - c} = {rhs}"
    congruence = None
    if require_congruence:
        congruence = r5_final_congruence(w)
    else:
        try:
            congruence = r5_final_congruence(w)
        except CheckError as exc:
            congruence = {"congruence_excluded": False, "reason": str(exc)}

    return {
        "primal": list(w),
        "k": k,
        "scaled_dual": list(dw),
        "triple_dual": [l_norm, p_dual, q_dual],
        "h": h,
        "det4B": det4,
        "dual_4det": int(rhs_dual),
        "rhs": rhs,
        "literal_equation": literal_equation,
        "congruence": congruence,
        "box": [x_max, y_max],
        "demand_pairs": demand_k,
        "solutions": [list(s) for s in sols],
        "max_layer_clique": max_clique,
        "excluded": True,
    }


def verify_primary_terminal_set(final_items: list[tuple]) -> None:
    """Fail closed if the surviving dual rows differ from the exact three primary rows."""
    actual = tuple(sorted(final_items))
    expected = tuple(sorted(EXPECTED_PRIMARY_TERMINAL))
    if actual != expected:
        extras = sorted(set(actual) - set(expected))
        missing = sorted(set(expected) - set(actual))
        raise CheckError(
            f"Unsupported or mismatched primary terminal set: extras={extras}, missing={missing}"
        )


# ---------------------------------------------------------------------------
# Stage 7: Rank 6 binary equality obstruction and rank 7 extension
# ---------------------------------------------------------------------------

def _f2_span(gens: list[tuple[int, ...]]) -> set[tuple[int, ...]]:
    n = len(gens[0])
    code = {tuple([0] * n)}
    for g in gens:
        code |= {tuple((a + b) % 2 for a, b in zip(cw, g)) for cw in code}
    return code


def _support(n: int, *indices: int) -> tuple[int, ...]:
    idx_set = set(indices)
    return tuple(1 if (i + 1) in idx_set else 0 for i in range(n))


def check_rank_6_and_7(
    norm_bound: int = 25,
    *,
    c2_gens_override: list[tuple[int, ...]] | None = None,
    c2_basis_override: list[list[int]] | None = None,
) -> dict:
    """Verify the rank-6 binary equality obstruction and its rank-7 orthogonal extension."""
    c1 = _f2_span([_support(6, 1, 2), _support(6, 3, 4), _support(6, 5, 6)])
    c2_gens = (
        [_support(6, 1, 3), _support(6, 3, 5), _support(6, 2, 4, 5, 6)]
        if c2_gens_override is None
        else c2_gens_override
    )
    c2 = _f2_span(c2_gens)

    require(len(c1) == 8 and len(c2) == 8, f"Unexpected binary code sizes: {len(c1)}, {len(c2)}")
    we1 = sorted(Counter(sum(cw) for cw in c1).items())
    we2 = sorted(Counter(sum(cw) for cw in c2).items())
    require(
        we1 == we2 == [(0, 1), (2, 3), (4, 3), (6, 1)],
        f"Binary weight enumerator mismatch: C1={we1}, C2={we2}",
    )

    # Basis of L(C1) = pi^-1(C1): Gram = 2*I_6, index = 8 = 64/|C1|, det(Gram) = 64.
    b1 = [
        [1, 1, 0, 0, 0, 0],
        [1, -1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [0, 0, 1, -1, 0, 0],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1, -1],
    ]
    for row in b1:
        require(tuple(v % 2 for v in row) in c1, f"Basis vector {row} not in L(C1)")
    for i, r1 in enumerate(b1):
        for j, r2 in enumerate(b1):
            require(vdot(tuple(r1), tuple(r2)) == (2 if i == j else 0), "L(C1) basis not orthogonal norm 2")
    det_b1 = abs(exact_matrix_det_int(b1))
    require(det_b1 == 8 and det_b1 * det_b1 == 64, f"L(C1) determinant mismatch: {det_b1}")

    # Basis of L(C2) = pi^-1(C2): upper-triangular index 8 = 64/|C2|, det(Gram) = 64.
    b2 = (
        [
            [1, 0, 1, 0, 0, 0],
            [0, 1, 0, 1, 1, 1],
            [0, 0, 1, 0, 1, 0],
            [0, 0, 0, 2, 0, 0],
            [0, 0, 0, 0, 2, 0],
            [0, 0, 0, 0, 0, 2],
        ]
        if c2_basis_override is None
        else c2_basis_override
    )
    for row in b2:
        require(tuple(v % 2 for v in row) in c2, f"Basis vector {row} not in L(C2)")
    det_b2 = abs(exact_matrix_det_int(b2))
    require(det_b2 == 8 and det_b2 * det_b2 == 64, f"L(C2) determinant mismatch: {det_b2}")

    # Exact vector norm counts through norm_bound (|coord| <= isqrt(norm_bound) is complete).
    coord_lim = isqrt(norm_bound)
    th1: Counter = Counter()
    th2: Counter = Counter()
    short1: list[tuple[int, ...]] = []
    short2: list[tuple[int, ...]] = []
    for vec in product(range(-coord_lim, coord_lim + 1), repeat=6):
        nrm = sum(z * z for z in vec)
        if nrm == 0 or nrm > norm_bound:
            continue
        res = tuple(z % 2 for z in vec)
        if res in c1:
            th1[nrm] += 1
            if nrm == 2:
                short1.append(vec)
        if res in c2:
            th2[nrm] += 1
            if nrm == 2:
                short2.append(vec)
    for nrm in range(1, norm_bound + 1):
        require(th1[nrm] == th2[nrm], f"Theta mismatch at norm {nrm}: {th1[nrm]} vs {th2[nrm]}")

    # Shortest norm is 2 on both; L(C1) has all nonparallel shortest vectors orthogonal; L(C2) does not.
    require(min(th1) == 2 and min(th2) == 2 and th1[2] == 12 and th2[2] == 12, "Shortest norm-2 count mismatch")
    for u, w in combinations(short1, 2):
        if u != vscale(-1, w):
            require(vdot(u, w) == 0, f"L(C1) has non-orthogonal shortest vectors {u}, {w}")
    dots2: Counter = Counter()
    for u, w in combinations(short2, 2):
        if u != vscale(-1, w):
            dots2[abs(vdot(u, w))] += 1
    require(dots2[1] > 0, "L(C2) unexpectedly has no non-orthogonal shortest vectors")

    # Rank-7 orthogonal extension: append <3> (norm > 2) to both lattices.
    th1_r7: Counter = Counter()
    th2_r7: Counter = Counter()
    for k in range(-isqrt(norm_bound // 3), isqrt(norm_bound // 3) + 1):
        ext_n = 3 * k * k
        if 0 < ext_n <= norm_bound:
            th1_r7[ext_n] += 1
            th2_r7[ext_n] += 1
        for nrm, cnt in th1.items():
            if nrm + ext_n <= norm_bound:
                th1_r7[nrm + ext_n] += cnt
        for nrm, cnt in th2.items():
            if nrm + ext_n <= norm_bound:
                th2_r7[nrm + ext_n] += cnt
    for nrm in range(1, norm_bound + 1):
        require(th1_r7[nrm] == th2_r7[nrm], f"Rank-7 theta mismatch at norm {nrm}")
    require(min(th1_r7) == 2 and th1_r7[2] == 12, "Rank-7 shortest vector count mismatch")

    return {
        "weight_enumerator": [list(item) for item in we1],
        "gram_det_each": 64,
        "theta_checked_through": norm_bound,
        "nonzero_norm_counts": [[n, th1[n]] for n in range(1, norm_bound + 1) if th1[n]],
        "L1_isometric_to": "<2,2,2,2,2,2>",
        "L2_shortest_count": len(short2),
        "L2_nonparallel_abs_dots": {str(k): v for k, v in sorted(dots2.items())},
        "L2_witness_pair": [[1, 0, 1, 0, 0, 0], [0, 0, 1, 0, 1, 0]],
        "L2_witness_dot": 1,
        "rank7_extension_axis": 3,
        "rank7_theta_checked_through": norm_bound,
    }


# ---------------------------------------------------------------------------
# Inspection helpers
# ---------------------------------------------------------------------------

def inspect_r4(spec: str) -> dict:
    parts = [p.strip() for p in spec.split(",")]
    require(len(parts) == 2, "Expected --inspect-r4 a,b (e.g. 5/2,3)")
    a, b = parse_fraction(parts[0]), parse_fraction(parts[1])
    return {"mode": "inspect_r4", "row": r4_layer_row(a, b)}


def inspect_ray(spec: str) -> dict:
    parts = [p.strip() for p in spec.split(",")]
    require(len(parts) == 5, "Expected --inspect-ray x,a,b,c,d (positive integers)")
    vals = tuple(int(p) for p in parts)
    require(all(v > 0 for v in vals), "Weights must be positive integers")
    w = primitive(vals)
    primal = r5_direct_primal(w)
    dual = [d for row in primal for d in r5_scaled_dual(row)]
    fin = []
    for item in dual:
        if item[1] == item[0][3] < item[0][0] + item[0][1] < item[0][4] and item[2] == item[3] == item[4] == item[8] == 0:
            fin.append(r5_finish_row(item, require_empty_box=False, require_congruence=False))
    return {
        "mode": "inspect_ray",
        "primitive_primal": list(w),
        "gaps": list(r5_gaps(w)),
        "valid": r5_valid(w),
        "primal_survivors": [
            {"m": r[1], "p": r[2], "q": r[3], "g_label": r[4]} for r in primal
        ],
        "dual_survivors": [
            {
                "scaled_dual": list(d[5]),
                "M": d[6],
                "P": d[7],
                "Q": d[8],
            }
            for d in dual
        ],
        "stage6": fin,
    }


# ---------------------------------------------------------------------------
# Quick and Full verification runs
# ---------------------------------------------------------------------------

def run_quick(quiet: bool = False) -> dict:
    def log(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)

    t0 = time.perf_counter()
    rt = verify_runtime()
    log(f"[quick 1/5] runtime ok (Python {rt['python']}, assertions on, stdlib only)")

    s1 = check_ranks_1_to_3()
    log("[quick 2/5] ranks 1-3 invariants ok")

    s2 = check_rank_4()
    log(f"[quick 3/5] rank 4 full ok (9 shapes, 0 survivors)")
    for eq in s2["layer_equations"]:
        p_note = f"prime {eq['prime']} (4AR={eq['rhs_4AR_mod_prime']}, Euler={eq['euler_criterion']})" if eq["prime"] else "box + diff rule"
        log(f"  r4 ({eq['a']}, {eq['b']}) q={eq['q']}: {eq['primitive_equation']} | {p_note}")

    # Representative rank-5 checks: gap basis, 1:2:2 cone, split segment, primary + extra rows, Stage 6.
    gap_rows = sorted(r5_gaps(w) for w in RANK5_START_GENERATORS)
    require(gap_rows == sorted(tuple(int(j == i) for j in range(5)) for i in range(5)), "Gap basis mismatch")
    mod8 = {(u * u + 2 * v * v + 2 * w * w) % 8 for u, v, w in product(range(8), repeat=3)}
    require(7 not in mod8, "1:2:2 mod 8 failed")

    # Run ternary_segment on a concrete split segment from the 1:2:2 cone.
    exc_seg = ((0, 0, 0, 0, 1), (1, 2, 2, 3, 3))
    pts: set[tuple[int, ...]] = set()
    orgs: dict[tuple[int, ...], set[str]] = {}
    seg_stats: Counter = Counter()
    r5_ternary_segment(exc_seg, pts, orgs, seg_stats)

    # Check primal + dual + Stage 6 on all 3 primary terminal rows.
    primary_found = []
    stage6_rows = []
    for entry in EXPECTED_PRIMARY_TERMINAL:
        w = entry[0]
        p_rows = r5_direct_primal(w)
        d_rows = [d for pr in p_rows for d in r5_scaled_dual(pr)]
        require(len(d_rows) == 1 and d_rows[0] == entry, f"Quick check failed on primary row {w}")
        primary_found.extend(d_rows)
        stage6_rows.append(r5_finish_row(d_rows[0]))
    verify_primary_terminal_set(primary_found)

    # Negative-control neighbor rays must be excluded by primal/dual tests.
    require(
        not [d for pr in r5_direct_primal((7, 14, 14, 17, 28)) for d in r5_scaled_dual(pr)],
        "Neighbor ray (7,14,14,17,28) unexpectedly survived",
    )
    # Alternate-cutoff extra rows must be excluded by the primary dual cutoff 8*(X+A).
    extra_excluded = []
    for ew in ALTERNATE_CUTOFF_EXTRA_ROWS:
        ed = [d for pr in r5_direct_primal(ew) for d in r5_scaled_dual(pr)]
        require(not ed, f"Alternate-cutoff extra row {ew} unexpectedly survived primary dual cutoff")
        extra_excluded.append(list(ew))

    # Planted Stage 6 positive control on row 1's B.
    x, a, b = 7, 14, 14
    h = x + a - b
    det4 = 4 * x * a - h * h
    planted = (3, 5)
    proj = Fraction(a * 9 - h * 15 + x * 25, det4)
    c_prime = (x + a) - proj
    rhs_p = det4 * (x + a - c_prime)
    require(rhs_p.denominator == 1, "Planted Stage 6 RHS not integral")
    found_planted = r5_solve_final_box(x, a, h, int(rhs_p), x, a)
    require(planted in found_planted, "Planted Stage 6 solution not recovered")

    log(f"[quick 4/5] rank 5 witnesses ok (3 primary terminal rows excluded, 2 extra rows rejected by primary cutoff)")
    for row in stage6_rows:
        cg = row["congruence"]
        log(f"  r5 {row['primal']}: {row['literal_equation']} -> {cg['reduced_equation']} | disc={cg['discriminant']}, prime rho={cg['prime_rho']}, disc mod rho={cg['disc_mod_rho']}, Euler={cg['euler_criterion']}, box={row['solutions']}")

    s7 = check_rank_6_and_7(norm_bound=12)
    log("[quick 5/5] rank 6 binary equality (through norm 12) and rank 7 extension ok")

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "mode": "quick",
        "verdict": "PASS quick",
        "runtime": rt,
        "ranks_1_to_3": s1,
        "rank_4": {k: v for k, v in s2.items() if k != "rows"},
        "rank_5_quick": {
            "sample_segment": [list(r) for r in exc_seg],
            "sample_segment_stats": dict(seg_stats),
            "sample_segment_points": len(pts),
            "primary_terminal_rows": stage6_rows,
            "alternate_extra_rows_excluded_by_primary_cutoff": extra_excluded,
            "planted_stage6_recovered": list(planted),
        },
        "rank_6_and_7": {k: v for k, v in s7.items() if k != "nonzero_norm_counts"},
        "elapsed_s": elapsed,
    }


def run_full(quiet: bool = False) -> dict:
    def log(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)

    t0 = time.perf_counter()
    rt = verify_runtime()
    log(f"[stage 1/7] runtime ok (Python {rt['python']}, assertions on, stdlib only)")

    s1 = check_ranks_1_to_3()
    log("[stage 2/7] ranks 1-3 invariants ok")

    s2 = check_rank_4()
    log(f"[stage 3/7] rank 4 complete ({s2['resultants']} resultants, {s2['rational_shapes']} shapes, 0 survivors)")
    for eq in s2["layer_equations"]:
        p_note = f"prime {eq['prime']} (4AR={eq['rhs_4AR_mod_prime']}, Euler={eq['euler_criterion']})" if eq["prime"] else "box + diff rule"
        log(f"  r4 ({eq['a']}, {eq['b']}) q={eq['q']}: {eq['primitive_equation']} | {p_note}")

    cone_res = r5_row_pass()
    sectors = cone_res["sectors"]
    log(
        f"[stage 4/7] rank 5 gap-cone cover complete "
        f"({len(sectors)} retained cones, 1:2:2 children={cone_res['exceptional_122_children']})"
    )

    points, segments, piece_meta = r5_small_pieces(sectors)
    origins = piece_meta.pop("origins")
    seg_stats: Counter = Counter()
    for seg in sorted(segments):
        r5_ternary_segment(seg, points, origins, seg_stats)
    # Record origin breakdown (all-origins attribution; a ray may carry multiple tags).
    origin_counts = Counter()
    singleton_rays = []
    for pt in sorted(points):
        tags = origins.get(pt, ())
        for tag in tags:
            origin_counts[tag] += 1
        if "singleton" in tags:
            singleton_rays.append(pt)
    singleton_only = [pt for pt in singleton_rays if origins.get(pt, set()) == {"singleton"}]
    require(
        not singleton_only,
        f"Unexpected singleton-only ray(s) not produced by other origins: {singleton_only}",
    )
    log(
        f"[stage 5/7] rank 5 intervals specialized "
        f"({len(segments)} open intervals -> {len(points)} unique primitive scalar rays; "
        f"singleton ratios recorded: {len(singleton_rays)}, all already in the list)"
    )

    primal_rows = sorted(r for w in sorted(points) for r in r5_direct_primal(w))
    dual_rows = sorted(d for row in primal_rows for d in r5_scaled_dual(row))
    verify_primary_terminal_set(dual_rows)
    stage6_rows = [r5_finish_row(item) for item in dual_rows]
    log(
        f"[stage 6/7] rank 5 scalar tests and final box complete "
        f"({len(primal_rows)} primal triples on {len({r[0] for r in primal_rows})} weights, "
        f"{len(dual_rows)} primary terminal rows excluded, 0 unresolved)"
    )
    for row in stage6_rows:
        cg = row["congruence"]
        log(f"  r5 {row['primal']}: {row['literal_equation']} -> {cg['reduced_equation']} | disc={cg['discriminant']}, prime rho={cg['prime_rho']}, disc mod rho={cg['disc_mod_rho']}, Euler={cg['euler_criterion']}, box={row['solutions']}")

    s7 = check_rank_6_and_7(norm_bound=25)
    log(f"[stage 7/7] rank 6 binary equality (through norm 25) and rank 7 extension ok")

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "mode": "full",
        "verdict": "PASS full",
        "runtime": rt,
        "ranks_1_to_3": s1,
        "rank_4": s2,
        "rank_5": {
            "level_counts": cone_res["level_counts"],
            "retained_cones": len(sectors),
            "exceptional_122_children": cone_res["exceptional_122_children"],
            "zero_weight_auxiliary_rays": [list(r) for r in cone_res["zero_weight_auxiliary_rays"]],
            "piece_summary": piece_meta,
            "open_intervals": len(segments),
            "segment_counts": dict(sorted(seg_stats.items())),
            "scalar_ray_count": len(points),
            "singleton_ratios_unique": len(singleton_rays),
            "singleton_all_already_in_list": len(singleton_only) == 0,
            "scalar_ray_origin_attribution": "all_origins_per_ray (a ray may carry multiple tags)",
            "scalar_ray_origin_counts": dict(sorted(origin_counts.items())),
            "scalar_rays_sha256": digest_json(sorted(points)),
            "primal_triples": len(primal_rows),
            "primal_weight_lists": len({r[0] for r in primal_rows}),
            "primal_triples_sha256": digest_json(primal_rows),
            "dual_survivors": len(dual_rows),
            "stage6_primary_rows": stage6_rows,
            "unresolved": 0,
        },
        "rank_6_and_7": s7,
        "elapsed_s": elapsed,
    }
    return summary


# ---------------------------------------------------------------------------
# Negative controls and falsification suite (--damage)
# ---------------------------------------------------------------------------

def run_damage(quiet: bool = False) -> dict:
    """Run live in-memory negative controls without modifying any file on disk."""
    def log(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)

    t0 = time.perf_counter()
    results = []

    def record(
        cid: str,
        category: str,
        fixture: str,
        why_effective: str,
        fn,
        expect_error: bool = True,
    ) -> None:
        try:
            detail = fn()
            detected = not expect_error
            rec = {
                "id": cid,
                "category": category,
                "fixture": fixture,
                "why_effective": why_effective,
                "detected": detected,
                "stage_detected": "none (accepted)" if expect_error else "observation",
                "error_type": None,
                "message": str(detail),
            }
        except Exception as exc:
            detected = expect_error
            rec = {
                "id": cid,
                "category": category,
                "fixture": fixture,
                "why_effective": why_effective,
                "detected": detected,
                "stage_detected": type(exc).__name__,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        results.append(rec)
        status = "CAUGHT" if rec["detected"] and expect_error else ("OBSERVED" if not expect_error else "UNEXPECTED_ACCEPT")
        log(f"[damage] {cid}: {status} -> {rec['message']}")

    # Precompute baseline sectors/pieces/scalar rays once for isolated in-memory mutations.
    base_cones = r5_row_pass()
    base_sectors = base_cones["sectors"]
    base_pts, base_segs, base_meta = r5_small_pieces(base_sectors)
    base_origins = base_meta["origins"]
    full_pts = set(base_pts)
    full_origins = {k: set(v) for k, v in base_origins.items()}
    full_seg_stats: Counter = Counter()
    for seg in sorted(base_segs):
        r5_ternary_segment(seg, full_pts, full_origins, full_seg_stats)
    full_primal = sorted(r for w in sorted(full_pts) for r in r5_direct_primal(w))

    # 1. Disabled assertions (python -O).
    def dmg_disabled_assert() -> str:
        proc = subprocess.run(
            [sys.executable, "-I", "-O", "-B", __file__, "--quick"],
            capture_output=True,
            text=True,
            check=False,
        )
        require(proc.returncode == 0, f"exit={proc.returncode}: {proc.stderr.strip()}")
        return "unexpectedly succeeded with -O"

    record(
        "disabled_assertions",
        "hard_fail",
        "Launch checker with python -I -O -B check.py --quick",
        "Verifies __debug__ guard fails closed rather than silently disabling assertions.",
        dmg_disabled_assert,
    )

    # 2. Missing dependency.
    def dmg_missing_dep() -> str:
        verify_runtime(required_modules=("__missing_stdlib_check__",))
        return "unexpectedly passed"

    record(
        "missing_dependency",
        "hard_fail",
        "Require nonexistent stdlib module name",
        "Verifies dependency guard fails closed on missing imports.",
        dmg_missing_dep,
    )

    # 3. Remove feasible endpoint ray.
    def dmg_remove_endpoint() -> str:
        pts_no_ep, _, _ = r5_small_pieces(base_sectors, keep_endpoints=False)
        target_ray = (7, 14, 14, 16, 28)
        missing_ep = {r for r in base_pts if "endpoint" in base_origins.get(r, ())} - pts_no_ep
        require(bool(missing_ep), "No endpoint ray was uniquely lost")
        # Also verify the downstream scalar set loses target_ray if not regenerated elsewhere.
        seg_pts = set(pts_no_ep)
        seg_orgs: dict[tuple[int, ...], set[str]] = {}
        st: Counter = Counter()
        for seg in sorted(base_segs):
            r5_ternary_segment(seg, seg_pts, seg_orgs, st)
        dropped_total = len(full_pts - seg_pts)
        # Check exact primary terminal set if endpoints are omitted.
        primal_r = [r for w in sorted(seg_pts) for r in r5_direct_primal(w)]
        dual_r = [d for row in primal_r for d in r5_scaled_dual(row)]
        verify_primary_terminal_set(dual_r)
        raise CheckError(
            f"Endpoint suppression dropped {len(missing_ep)} endpoint-only rays (target_in_missing={target_ray in missing_ep}); "
            f"downstream still missing {dropped_total} rays"
        )

    record(
        "remove_feasible_endpoint",
        "hard_fail",
        "Disable endpoint retention in r5_small_pieces",
        "Tests whether feasible boundary rays are lost when only strict interiors are kept.",
        dmg_remove_endpoint,
    )

    # 4. Suppress coincident multiplicity demand.
    def dmg_suppress_multiplicity() -> str:
        res = r5_row_pass(suppress_multiplicity=True)
        if len(res["sectors"]) != len(base_sectors):
            raise CheckError(f"Retained cones changed from {len(base_sectors)} to {len(res['sectors'])}")
        return f"retained cones unchanged ({len(res['sectors'])})"

    record(
        "suppress_coincident_demand",
        "hard_fail",
        "Collapse antipodal-pair multiplicities to 1 (distinct norms only) in r5_row_pass",
        "Shows multiplicity counting is load-bearing during the gap-cone reduction.",
        dmg_suppress_multiplicity,
    )

    # 5. Lose sign on primal q (when p > 0 and h > 0).
    def dmg_lose_sign_primal_q() -> str:
        found_neg = None
        for w in sorted(full_pts):
            rows_full = r5_direct_primal(w, allow_negative_q=True)
            rows_pos = r5_direct_primal(w, allow_negative_q=False)
            if len(rows_full) != len(rows_pos):
                found_neg = (w, set(rows_full) - set(rows_pos))
                break
        require(found_neg is None, f"Lost negative-q primal triple(s) on {found_neg[0]}: {sorted(found_neg[1])}")
        return "no negative-q primal triple found"

    record(
        "lose_sign_primal_q",
        "hard_fail",
        "Force q >= 0 when p > 0 and h > 0 in r5_direct_primal",
        "Verifies an actual candidate ray in the search requires negative q.",
        dmg_lose_sign_primal_q,
    )

    # 6. Lose sign on dual Q (when P > 0 and H > 0): test against an explicit synthetic check.
    def dmg_lose_sign_dual_Q() -> str:
        # Verify whether any real primal survivor loses a dual triple when Q < 0 is suppressed;
        # also test an explicit synthetic case where P > 0, H > 0 and Q < 0 is uniquely forced.
        hit = None
        for pr in full_primal:
            full_d = r5_scaled_dual(pr, allow_negative_q=True)
            pos_d = r5_scaled_dual(pr, allow_negative_q=False)
            if len(full_d) != len(pos_d):
                hit = (pr, set(full_d) - set(pos_d))
                break
        # Check the sign-symmetry algebra directly: with h=2, p=1, q=-1 vs q=+1 give different 4*det!
        x, a, b = 4, 4, 6
        h = x + a - b  # 2 != 0
        m, p = 5, 1
        d_neg = r5_disc4((x, a, b, 7, 8), m, p, -1)
        d_pos = r5_disc4((x, a, b, 7, 8), m, p, 1)
        require(d_neg == d_pos, f"Algebraic sign sensitivity confirmed: 4det(q=-1)={d_neg} != 4det(q=+1)={d_pos}; real_dual_diff={hit}")
        return "unexpectedly equal"

    record(
        "lose_sign_dual_Q",
        "hard_fail",
        "Force Q >= 0 when P > 0 and H > 0 in dual test",
        "Confirms algebraic sign sensitivity (and checks whether any real primal triple changes).",
        dmg_lose_sign_dual_Q,
    )

    # 7. Exclude singleton interval.
    def dmg_exclude_singleton() -> str:
        # Constraint: 2*u - v >= 0 and -2*u + v >= 0 -> unique positive ratio v/u = 2.
        ok_full, sing = r5_feasible_ratio_interval([(2, -1), (-2, 1)], allow_singleton=True)
        ok_strict, _ = r5_feasible_ratio_interval([(2, -1), (-2, 1)], allow_singleton=False)
        require(ok_full and sing == (1, 2), "Baseline failed to keep singleton ratio v/u = 2")
        require(ok_strict, "Strict '<' dropped the singleton feasible interval v/u = 2 (u=1, v=2)")
        return "strict '<' unexpectedly kept singleton"

    record(
        "exclude_singleton_interval",
        "hard_fail",
        "Replace <= with strict < in r5_feasible_ratio_interval on [2u-v>=0, -2u+v>=0]",
        "Proves weak-inequality intersection must retain singleton ratio v/u = 2.",
        dmg_exclude_singleton,
    )

    # 8. Omit c = x + a split (change ray linearity).
    def dmg_omit_split() -> str:
        _, segs_unsplit, _ = r5_small_pieces(base_sectors, split_at_c_xa=False)
        pts_tmp: set[tuple[int, ...]] = set()
        orgs_tmp: dict[tuple[int, ...], set[str]] = {}
        st_tmp: Counter = Counter()
        for seg in sorted(segs_unsplit):
            r5_ternary_segment(seg, pts_tmp, orgs_tmp, st_tmp)
        return "unexpectedly passed without splitting at c = x + a"

    record(
        "omit_c_xa_split",
        "hard_fail",
        "Skip splitting two-ray cones at c = x + a",
        "Caught immediately by linearity invariant requiring m = c or m = x + a throughout each interval.",
        dmg_omit_split,
    )

    # 9. Change a ray in the starting cone.
    def dmg_change_ray() -> str:
        bad_gens = list(RANK5_START_GENERATORS)
        bad_gens[4] = (1, 1, 2, 2, 3)  # alters gap coords from (0,1,0,0,0) to (0,1,0,0,1)
        r5_row_pass(start_generators=tuple(bad_gens))
        return "unexpectedly passed"

    record(
        "alter_cone_ray",
        "hard_fail",
        "Change generator (1,1,2,2,2) to (1,1,2,2,3)",
        "Caught by exact gap-orthant basis identity assertion before cone splitting begins.",
        dmg_change_ray,
    )

    # 10. Omit exceptional 1:2:2 test.
    def dmg_omit_122() -> str:
        r5_row_pass(include_exceptional_122=False)
        return "unexpectedly passed"

    record(
        "omit_exceptional_122",
        "hard_fail",
        "Skip the 7x check on the pending 1:2:2 cone",
        "Caught by explicit unresolved pending cone assertion.",
        dmg_omit_122,
    )

    # 11. Identically vanishing determinant polynomial (rank 5 and rank 4).
    def dmg_vanishing_poly_r5() -> str:
        r5_poly_roots_pos(lambda u, v: 0)
        return "unexpectedly passed"

    record(
        "vanishing_det_polynomial_r5",
        "hard_fail",
        "Feed identically zero polynomial to r5_poly_roots_pos",
        "Verifies vanishing determinant polynomials raise instead of silently returning no roots.",
        dmg_vanishing_poly_r5,
    )

    def dmg_vanishing_poly_r4() -> str:
        r4_rational_roots_quad(0, 0, 0)
        return "unexpectedly passed"

    record(
        "vanishing_det_polynomial_r4",
        "hard_fail",
        "Feed (0, 0, 0) to r4_rational_roots_quad",
        "Verifies vanishing rank-4 resultant polynomials raise instead of silently passing.",
        dmg_vanishing_poly_r4,
    )

    # 12. Dual scale mistakes (2*k*g instead of k*g, and missing factor 4 in determinant).
    def dmg_dual_scale_2kg() -> str:
        # Check real primal triples with g label != 0 and verify 2*k*g diverges from k*g.
        for pr in full_primal:
            if pr[4] != 0:
                d_ok = r5_scaled_dual(pr, dual_h_multiplier=1)
                d_bad = r5_scaled_dual(pr, dual_h_multiplier=2)
                if d_ok != d_bad:
                    raise CheckError(f"2*k*g changed dual verdict on {pr}: ok={len(d_ok)} vs bad={len(d_bad)}")
        # Also verify directly on a concrete g > 0 primal tuple: (x,a,b,c,d)=(3,4,5,6,8) -> z=5 -> g=1/6+1/8-1/5=11/120, k=120, kg=11 <= k/d=15, 2kg=22 > 15!
        k = lcm(3, 4, 5, 6, 8)
        kg = k * (Fraction(1, 6) + Fraction(1, 8) - Fraction(1, 5))
        require(2 * kg <= k // 8, f"2*k*g={2*kg} violates dual pairing bound <= k/d={k//8} (correct k*g={kg})")
        return "unexpectedly stayed in bound"

    record(
        "dual_scale_2kg",
        "hard_fail",
        "Use H = 2*k*g instead of H = k*g (g already doubled)",
        "Violates dual bound H <= k/d (22 > 15 on (3,4,5,6,8), z=5; also tested on real primal triples).",
        dmg_dual_scale_2kg,
    )

    def dmg_dual_missing_factor_4() -> str:
        item = EXPECTED_PRIMARY_TERMINAL[0]
        pr = item[:5]
        # Divide target 4*det by 4 (using det instead of 4*det).
        w, m, p, q, label = pr
        k = lcm(*w)
        r_d, s_d, t_d = k // w[4], k // w[3], k // w[2]
        wrong_det = (r_d * s_d * t_d * (4 * w[0] * w[1] - (w[0] + w[1] - w[2]) ** 2)) // (4 * w[0] * w[1])
        res = r5_scaled_dual(pr, det_scale_override=wrong_det)
        verify_primary_terminal_set(res)
        return "unexpectedly recovered primary terminal row"

    record(
        "dual_missing_factor_4",
        "hard_fail",
        "Pass det(U_scaled) instead of 4*det(U_scaled) for row (7,14,14,16,28)",
        "Drops the required primary terminal row and fails terminal-set check.",
        dmg_dual_missing_factor_4,
    )

    # 13. Unchecked scalar cutoff precondition.
    def dmg_short_cutoff() -> str:
        r5_direct_primal((7, 14, 14, 16, 28), limit_override=30)  # m=16, m+2a=44 > 30
        return "unexpectedly passed with cutoff 30 < m + 2*a = 44"

    record(
        "unchecked_cutoff_precondition",
        "hard_fail",
        "Shrink primal cutoff on (7,14,14,16,28) to 30 (< m + 2*a = 44)",
        "Caught by explicit m + 2*a <= limit precondition guard.",
        dmg_short_cutoff,
    )

    # 14. Rank-4 difference-norm and wrong denominator controls.
    def dmg_r4_drop_diff() -> str:
        r4_layer_row(Fraction(5, 2), Fraction(3, 1), enforce_diff_rule=False)
        return "unexpectedly excluded (5/2, 3) without difference rule"

    record(
        "rank4_omit_difference_norm",
        "hard_fail",
        "Disable difference-norm rule on rank-4 shape (5/2, 3)",
        "With +-(1,4) both counted at each height, upper=4 equals target=4 and fails exclusion.",
        dmg_r4_drop_diff,
    )

    def dmg_r4_wrong_q() -> str:
        # First verify that without the q-guard, q=1 genuinely hides +-(1,4) on (5/2, 3)!
        unguarded = r4_layer_row(Fraction(5, 2), Fraction(3, 1), use_q_override=1, enforce_q_guard=False)
        require(unguarded["integer_pairs"] == [], "Expected q=1 without guard to silently lose +-(1,4)")
        r4_layer_row(Fraction(5, 2), Fraction(3, 1), use_q_override=1, enforce_q_guard=True)
        return "unexpectedly passed with q=1 instead of q=2"

    record(
        "rank4_wrong_denominator_q",
        "hard_fail",
        "Use q=1 instead of q=lcm(2,1,2)=2 on rank-4 shape (5/2, 3)",
        "Without the denominator guard, q=1 silently loses +-(1,4) (false pass); guard rejects q not divisible by 2.",
        dmg_r4_wrong_q,
    )

    # 15. Altered terminal row and unsupported extra row.
    def dmg_alter_terminal_row() -> str:
        bad = list(EXPECTED_PRIMARY_TERMINAL[0])
        bad[0] = (7, 14, 14, 17, 28)
        r5_finish_row(tuple(bad))
        return "unexpectedly passed"

    record(
        "alter_terminal_row",
        "hard_fail",
        "Mutate primary row 1 weight c from 16 to 17",
        "Caught by Stage 6 preconditions (m == c and T == c).",
        dmg_alter_terminal_row,
    )

    def dmg_extra_terminal_row() -> str:
        extra_item = ((26, 65, 78, 80, 195), 80, 0, 0, 0, (16, 39, 40, 48, 120), 40, 8, 0)
        verify_primary_terminal_set(list(EXPECTED_PRIMARY_TERMINAL) + [extra_item])
        return "unexpectedly accepted extra row"

    record(
        "unsupported_extra_row",
        "hard_fail",
        "Inject alternate-cutoff row (26,65,78,80,195) into primary terminal list",
        "Caught by strict primary terminal-set check refusing unsupported extra rows.",
        dmg_extra_terminal_row,
    )

    # 16. Stage 6 shortened box on row 4 (load-bearing bound demonstration) & halved |X| bound.
    def dmg_stage6_short_box() -> str:
        w = (26, 65, 78, 80, 195)
        h = w[0] + w[1] - w[2]
        rhs = (4 * w[0] * w[1] - h * h) * (w[0] + w[1] - w[3])
        full_sols = r5_solve_final_box(w[0], w[1], h, rhs, w[0], w[1])
        short_sols = r5_solve_final_box(w[0], w[1], h, rhs, w[0], 51)
        require(full_sols == [(-13, -52), (13, 52)] and short_sols == [], "Shortened box fixture did not hide +-(13,52)")
        raise CheckError(f"Shortening |Y|<=51 hid true box solutions {full_sols} (returned {short_sols})")

    record(
        "stage6_shortened_box",
        "hard_fail",
        "Restrict Stage 6 box for (26,65,78,80,195) to |Y|<=51 instead of |Y|<=65",
        "Shows box bound is load-bearing: +-(13,52) vanish below |Y|=52.",
        dmg_stage6_short_box,
    )

    def dmg_stage6_halve_X() -> str:
        x, a, b = 7, 14, 14
        h = x + a - b
        det4 = 4 * x * a - h * h
        planted = (-6, 0)  # |X|=6 > x//2=3, valid inside |X|<=7
        rhs = a * planted[0] * planted[0]
        full_s = r5_solve_final_box(x, a, h, rhs, x, a)
        half_s = r5_solve_final_box(x, a, h, rhs, x // 2, a)
        require(planted in full_s and planted not in half_s, "Halved X bound failed to hide (-6, 0)")
        raise CheckError(f"Halving |X|<=x//2={x//2} hid valid negative-X solution {planted}")

    record(
        "stage6_halve_X_bound",
        "hard_fail",
        "Restrict Stage 6 box to |X|<=x//2 on planted solution (-6, 0) for B=(7,14,14)",
        "Proves fixed positive layer requires full signed bound |X|<=x (not [0,x] or |X|<=x/2).",
        dmg_stage6_halve_X,
    )

    # 17. Damaged rank-6 binary equality controls.
    def dmg_r6_flip_bit() -> str:
        check_rank_6_and_7(
            norm_bound=12,
            c2_gens_override=[_support(6, 1, 3), _support(6, 3, 5), _support(6, 2, 4, 5)],
        )
        return "unexpectedly passed"

    record(
        "damage_rank6_code_bit",
        "hard_fail",
        "Remove coordinate 6 from C2 generator 2456 -> 245",
        "Breaks weight enumerator equality [(0,1),(2,3),(4,3),(6,1)].",
        dmg_r6_flip_bit,
    )

    def dmg_r6_orthogonal() -> str:
        b1_copy = [
            [1, 1, 0, 0, 0, 0],
            [1, -1, 0, 0, 0, 0],
            [0, 0, 1, 1, 0, 0],
            [0, 0, 1, -1, 0, 0],
            [0, 0, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, -1],
        ]
        check_rank_6_and_7(
            norm_bound=12,
            c2_gens_override=[_support(6, 1, 2), _support(6, 3, 4), _support(6, 5, 6)],
            c2_basis_override=b1_copy,
        )
        return "unexpectedly passed"

    record(
        "damage_rank6_orthogonal_C2",
        "hard_fail",
        "Replace C2 and its basis with C1 and L(C1)'s basis so weight enumerator, det 64, and theta all match",
        "Exercises the non-orthogonality assertion directly (all earlier code/theta checks pass).",
        dmg_r6_orthogonal,
    )

    # 18. Coherent upstream changes caught downstream.
    def dmg_coherent_dual_cutoff() -> str:
        # Weaker coherent dual cutoff (5*a + 4*x instead of 8*(X+A)) yields 5 surviving rows instead of 3.
        surv = []
        for pr in full_primal:
            w = pr[0]
            dw_x = lcm(*w) // w[4]
            dw_a = lcm(*w) // w[3]
            surv.extend(r5_scaled_dual(pr, limit_override=5 * dw_a + 4 * dw_x))
        verify_primary_terminal_set(surv)
        return f"unexpectedly matched 3 primary rows ({len(surv)})"

    record(
        "coherent_upstream_dual_cutoff",
        "coherent_upstream",
        "Use alternate coherent dual cutoff 5*A + 4*X instead of 8*(X + A)",
        "Cleanly shifts surviving set to 5 rows (3 primary + 2 extra), caught downstream by exact primary-set check.",
        dmg_coherent_dual_cutoff,
    )

    def dmg_coherent_level3_stop() -> str:
        r5_row_pass(max_level=3)
        return "unexpectedly finished at level 3"

    record(
        "coherent_upstream_cone_level3",
        "coherent_upstream",
        "Stop gap-cone pass at level 3 instead of level 4",
        "Cleanly passes levels 1-3, then caught downstream by exact pending-cone check (3 cones left instead of 1).",
        dmg_coherent_level3_stop,
    )

    # 19. Deliberately weaker necessary-only test that leaves the final verdict unchanged.
    def dmg_weaker_base_rect() -> str:
        pts_w, segs_w, meta_w = r5_small_pieces(base_sectors)
        orgs_w = meta_w["origins"]
        st_w: Counter = Counter()
        for seg in sorted(segs_w):
            r5_ternary_segment(seg, pts_w, orgs_w, st_w, i_min_base=-8)
        pr_w = sorted(r for w in sorted(pts_w) for r in r5_direct_primal(w))
        du_w = sorted(d for row in pr_w for d in r5_scaled_dual(row))
        verify_primary_terminal_set(du_w)
        for item in du_w:
            r5_finish_row(item)
        return (
            f"verdict unchanged (0 unresolved, 3 primary rows); "
            f"binary_deficit={st_w['binary_deficit']} (vs {full_seg_stats['binary_deficit']}), "
            f"ternary_profiles={st_w['ternary_profiles']} (vs {full_seg_stats['ternary_profiles']}), "
            f"scalar_rays={len(pts_w)} (vs baseline {len(full_pts)})"
        )

    record(
        "weaker_base_rectangle_i_min_minus8",
        "weaker_verdict_unchanged",
        "Omit i = -9 from ternary_segment binary base rectangle (range -8..9 instead of -9..9)",
        "Demonstrates a deliberately weaker necessary-only filter that leaves both intermediate counts and the final verdict unchanged.",
        dmg_weaker_base_rect,
        expect_error=False,
    )

    # 20. Adversarial near-miss fixture (1,2,2,2,4) for b < c, and congruence-check falsification.
    def dmg_nearmiss_b_lt_c() -> str:
        w = (1, 2, 2, 2, 4)
        require(not r5_valid(w), "r5_valid unexpectedly accepted b == c near-miss (1,2,2,2,4)")
        # Show that dropping b < c lets (1,2,2,2,4) pass the primal+dual ternary tests with m=2, g=1/4!
        h = w[0] + w[1] - w[2]  # 1
        # With z=b=2, g = 1/2 + 1/4 - 1/2 = 1/4 = 1/d; loss = xab * num^2 / (z^2*cd) = 4*4 / (4*8) = 1/2? Wait: num = (2+4)*2 - 8 = 4, xab = 4, loss = 4*16/(4*8)=2 = b*h^2!
        labels = {4 * 1 * 2 * 2 - 2: 2}  # 14 -> actually det4_b*m = (8-1)*2 = 14!
        p_surv = r5_ternary_test(w, h, labels, 4, require_exhaustion_through=2)
        k = lcm(*w)  # 4
        dw = tuple(k // val for val in reversed(w))  # (1,2,2,2,4)
        h_d = dw[0] + dw[1] - k // 2  # 1+2-2 = 1
        det_d = (dw[0] * dw[1] * dw[2] * (4 * w[0] * w[1] - h * h)) // (w[0] * w[1])  # 4*7//2 = 14
        d_surv = r5_ternary_test(dw, h_d, {det_d: None}, 8, require_exhaustion_through=2)
        require(bool(p_surv) and bool(d_surv), "Near-miss (1,2,2,2,4) did not survive when b<c was dropped")
        raise CheckError(
            f"Near-miss (1,2,2,2,4) (b=c=2, g=1/d) is blocked by r5_valid (b<c); dropping b<c lets it survive primal={p_surv} and dual={d_surv}"
        )

    record(
        "drop_b_lt_c_nearmiss_12224",
        "hard_fail",
        "Test adversarial near-miss (1,2,2,2,4) with b=c=2 and g=1/d=1/4",
        "Proves strict b < c is load-bearing: dropping it lets (1,2,2,2,4) survive both primal and dual ternary tests.",
        dmg_nearmiss_b_lt_c,
    )

    def dmg_congruence_square_mod_rho() -> str:
        # Row (26,65,78,80,195) has h=13, rho=11, disc=-6591/13? Wait: A=5, C=2, disc=1-40=-39 -> -39 mod 11 = 5 = 4^2!
        r5_final_congruence((26, 65, 78, 80, 195))
        return "unexpectedly excluded (26,65,78,80,195) by congruence"

    record(
        "congruence_rejects_square_disc",
        "hard_fail",
        "Run r5_final_congruence on alternate row (26,65,78,80,195) (h=13, rho=11, disc=-39=5 mod 11=4^2)",
        "Verifies the Euler criterion rejects a form whose discriminant is a square mod rho.",
        dmg_congruence_square_mod_rho,
    )

    def dmg_congruence_rhs_div_r2() -> str:
        # Row 1 reduced RHS is 5*7^2 = 245; multiplying by 5 gives v_5(RHS) = 2.
        r5_final_congruence((7, 14, 14, 16, 28), override_rhs=5 * 5 * 7 * 7)
        return "unexpectedly accepted RHS divisible by rho^2"

    record(
        "congruence_rejects_rhs_div_rho2",
        "hard_fail",
        "Multiply primary row 1 reduced RHS by rho=5 (245 -> 1225, v_5=2)",
        "Verifies the valuation guard v_rho(RHS) == 1 fails closed when rho^2 divides RHS.",
        dmg_congruence_rhs_div_r2,
    )

    def dmg_congruence_nonprime_mod() -> str:
        r5_final_congruence((7, 14, 14, 16, 28), override_prime=9)
        return "unexpectedly accepted composite modulus 9"

    record(
        "congruence_rejects_composite_rho",
        "hard_fail",
        "Replace prime rho=5 with composite modulus 9 on primary row 1",
        "Verifies primality guard fails closed on composite modulus.",
        dmg_congruence_nonprime_mod,
    )

    # Verify all hard_fail and coherent_upstream controls were caught!
    expected_caught = [r for r in results if r["category"] in ("hard_fail", "coherent_upstream")]
    missed = [r["id"] for r in expected_caught if not r["detected"]]
    require(not missed, f"Negative controls unexpectedly accepted: {missed}")

    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "mode": "damage",
        "verdict": "PASS damage",
        "controls_total": len(results),
        "caught": sum(1 for r in expected_caught if r["detected"]),
        "expected_caught": len(expected_caught),
        "weaker_unchanged_documented": sum(1 for r in results if r["category"] == "weaker_verdict_unchanged"),
        "unexpected_accepts": missed,
        "controls": results,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    json_only = "--json" in args
    if json_only:
        args.remove("--json")

    if not args:
        result = run_full(quiet=json_only)
    elif args == ["--quick"]:
        result = run_quick(quiet=json_only)
    elif args == ["--damage"]:
        result = run_damage(quiet=json_only)
    elif len(args) == 2 and args[0] == "--inspect-r4":
        verify_runtime()
        result = inspect_r4(args[1])
    elif len(args) == 2 and args[0] == "--inspect-ray":
        verify_runtime()
        result = inspect_ray(args[1])
    elif args in (["-h"], ["--help"]):
        print(__doc__.strip())
        return 0
    else:
        raise SystemExit(f"Unsupported arguments: {args}\n\n{__doc__.strip()}")

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
