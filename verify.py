#!/usr/bin/env python3
"""Exact finite checks for the one-batch ridge proof. Python 3.9+, stdlib only.

No simulation and no external data. The general inequalities are proved in main.tex.
Run with python3 -I -B verify.py. Optimized mode disables assertions and is rejected.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import gcd, isqrt

if not __debug__:
    raise SystemExit("Assertions are required. Omit -O and -OO.")


def dot(x, y):
    assert len(x) == len(y)
    return sum(a * b for a, b in zip(x, y))


@lru_cache(None)
def coefficients(h):
    """Integer Fourier coefficients of the unnormalized eighth power."""
    counts = {0: 1}
    for _ in range(4):
        nxt = Counter()
        for j, w in counts.items():
            for i in range(h):
                nxt[j+i] += w
        counts = nxt
    a = Counter()
    for i, x in counts.items():
        for j, y in counts.items():
            a[i-j] += x*y
    assert sum(a.values()) == h**8 and 4*a[0] >= h**7
    assert all(a[-j] == x for j, x in a.items())
    assert set(a) == set(range(-4*(h-1), 4*(h-1)+1))
    return a


def frequency_checks():
    """Compare the full two-center Fourier polynomials, including empty classes."""
    good = 0
    failures = []
    pairs = [(q, q//8) for q in (16, 32, 64, 128, 256)]
    for q, h in pairs + [(16, 3), (13, 3)]:
        freq = [[] for _ in range(q)]
        a = coefficients(h)
        for j in a:
            freq[j % q].append(j)
        assert freq[0] == [0] and freq[-1] == [-1]
        bad = 0
        for js in freq:
            # Both shifts enter with the same sign in P_u * P_v.
            left = {(j, l): a[j]*a[l] for j in js for l in js}
            right = {(j, j): a[j]*sum(a[l] for l in js) for j in js}
            bad += left != right
        if (q, h) in pairs:
            assert bad == 0 and 8*(h-1) < q
            good += q
        else:
            failures.append(bad)
    assert failures == [1, 4]
    print(f"Fourier: {good} alias-free characters, bad classes at q=16,13: {failures}")


# Direct probability arithmetic for a small end-to-end experiment.
# At q=16, centers in quarters give powers of a primitive 64th root x.
# Polynomials modulo x^32+1 store numerators exactly, including negative powers.
Q = 16
HALF = 2*Q
COEFF = (1, 2, 3, 4, 1)


def add_term(poly, exponent, weight):
    turns, j = divmod(exponent, HALF)
    w = poly.get(j, 0) + (-weight if turns % 2 else weight)
    if w:
        poly[j] = w
    else:
        poly.pop(j, None)


def check_mass(law, denominator):
    total = {}
    for p in law:
        for j, v in p.items():
            add_term(total, j, v)
    assert total == {0: denominator}


@lru_cache(None)
def scalar_num(center4, coefficient=1, h=2):
    """Push the scalar law through multiplication in Z/16. Common denominator q*a0."""
    a = coefficients(h)
    out = [{} for _ in range(Q)]
    for z in range(Q):
        for j, w in a.items():
            add_term(out[coefficient*z % Q], j*(4*z-center4), w)
    check_mass(out, Q*a[0])
    return out


def convolve(left, right):
    out = [{} for _ in range(Q)]
    for i, p in enumerate(left):
        if not p:
            continue
        for j, r in enumerate(right):
            dest = out[(i+j) % Q]
            for u, a in p.items():
                for v, b in r.items():
                    add_term(dest, u+v, a*b)
    return out


@lru_cache(None)
def compressed_num(centers4):
    assert len(centers4) == len(COEFF)
    law = [{0: 1}] + [{} for _ in range(Q-1)]
    for shift, mult in zip(centers4, COEFF):
        law = convolve(law, scalar_num(shift, mult))
    check_mass(law, (Q*coefficients(2)[0])**len(COEFF))
    return law


def direct_state_checks():
    # Both factors are off-grid. At the Nyquist collision the laws differ.
    for h in (2, 3):
        after = convolve(scalar_num(1, 1, h), scalar_num(-2, 1, h))
        fresh = convolve(scalar_num(-1, 1, h), scalar_num(0, 1, h))
        assert (after == fresh) == (h == 2)
    rows = [(1, 0, 1), (0, 1, -1), (1, 1, 1), (1, -1, -1),
            (1, 0, 1), (0, 1, 0), (1, 0, -1), (0, 1, 1)]
    assert all(a*a+b*b <= 2 and abs(y) <= 1 for a, b, y in rows)

    def centers4(indices):
        # Toy scale s=2, n=8, so four times the center is the raw sum.
        vals = [(a*a, a*b, b*b, a*y, b*y)
                for a, b, y in (rows[i] for i in sorted(indices))]
        return tuple(map(sum, zip(*vals)))

    all_rows = set(range(8))
    full = centers4(all_rows)
    assert full[:3] == (5, 0, 5)
    old = compressed_num(full)
    zero = compressed_num((0,)*5)
    denom = (Q*coefficients(2)[0])**5
    total = nonuniform = wrong_sign = missing_zero = 0
    deleted_multisets = set()
    for pair in combinations(range(8), 2):
        deleted_multisets.add(tuple(sorted(rows[i] for i in pair)))
        deleted = centers4(pair)
        retained = centers4(all_rows.difference(pair))
        assert tuple(x-y for x, y in zip(full, deleted)) == retained
        updated = convolve(old, compressed_num(tuple(-x for x in deleted)))
        new = compressed_num(retained)
        fresh = convolve(new, zero)
        check_mass(updated, denom**2)
        assert updated == fresh
        total += 1
        nonuniform += any(p != fresh[0] for p in fresh)
        wrong_sign += convolve(old, compressed_num(deleted)) != fresh
        single = [{j: denom*w for j, w in p.items()} for p in new]
        missing_zero += single != fresh
    assert total == nonuniform == missing_zero == 28 and wrong_sign == 27
    assert len(deleted_multisets) == 22
    print(f"State law: {total} index pairs ({len(deleted_multisets)} submultisets) "
          f"x {Q} residues, exact off-grid arithmetic, "
          f"wrong sign rejected {wrong_sign}, missing zero draw rejected {missing_zero}")


def lattice_points(dim, radius_sq):
    if dim == 0:
        yield ()
        return
    limit = isqrt(radius_sq)
    for i in range(-limit, limit+1):
        for tail in lattice_points(dim-1, radius_sq-i*i):
            yield (i,) + tail


def code_checks():
    # Exhaustive over *both* the coefficient vector and the difference.
    pairs = list(product(range(16), repeat=2))
    for x, y in pairs:
        hits = sum((a*x+b*y) % 16 == 0 for a, b in pairs)
        assert hits == 16*gcd(16, x, y)
    assert gcd(16, 8, 0) == 8

    # d=2, D=5, toy scale s=1. Use the actual ball and a larger difference ball.
    q = 1 << 16
    alpha = (1, 6, 36, 216, 1296)

    def phi(z):
        return dot(alpha, z) % q

    union_numerator = tested = 0
    for v in lattice_points(5, 32):
        if any(v):
            assert phi(v) != 0
            union_numerator += gcd(q, *v)
            tested += 1
    assert union_numerator < q
    decoded = {}
    for z in lattice_points(5, 8):
        assert phi(z) not in decoded
        decoded[phi(z)] = z
        assert phi(tuple(x % q for x in z)) == phi(z)
    assert len(decoded) < q and decoded[0] == (0,)*5
    print(f"Code: {len(pairs)**2} modular trials, {tested} differences, "
          f"{len(decoded)} lifts, exact collision union bound {union_numerator}/{q}")


def falling(n, v):
    out = 1
    for i in range(v):
        out *= n-i
    return out


def walk_counts(p):
    """Canonical vertex sequences. Return counts by (#vertices, #unordered edges)."""
    ans = Counter()

    def visit(seq, v):
        if len(seq) == 2*p:
            mult = Counter((min(a, b), max(a, b))
                           for a, b in zip(seq, seq[1:] + [0]))
            if all(w % 2 == 0 for w in mult.values()):
                ans[v, len(mult)] += 1
            return
        for j in range(v+1):
            visit(seq + [j], max(v, j+1))

    visit([0], 1)
    return ans


def direct_trace_four(allow_zero):
    # Independent enumeration of 4 by 4 symmetric matrices. If zeros are
    # included, P(0)=1/2, P(+1)=P(-1)=1/4. Otherwise use uniform signs.
    upper = [(i, j) for i in range(4) for j in range(i, 4)]
    values = (-1, 0, 1) if allow_zero else (-1, 1)
    total = mass = 0
    matrix = [[0]*4 for _ in range(4)]
    for signs in product(values, repeat=len(upper)):
        for (i, j), x in zip(upper, signs):
            matrix[i][j] = matrix[j][i] = x
        weight = 1 << signs.count(0)
        mass += weight
        # tr(X^4) = ||X^2||_F^2
        total += weight * sum((a*row[0]+b*row[1]+c*row[2]+d*row[3])**2
                              for a, b, c, d in matrix for row in matrix)
    assert mass == (4 if allow_zero else 2)**len(upper)
    return F(total, mass)


def matrix_checks():
    counts = []
    for p in range(1, 6):
        d = 2**p
        k = isqrt(d-1)+1+p
        patterns = walk_counts(p)
        assert patterns[1, 1] == 1
        counts.append(sum(patterns.values()))
        for v, edges in patterns:
            assert v-1 <= edges <= p
            # Square the inequality to work exactly also for nonsquare d.
            assert (k*falling(d, v))**2 <= d**(2+edges)*falling(k, v)**2
        if p == 2:
            assert d == k == 4
            for sparse in (False, True):
                expected = sum(F(weight*falling(d, v), 2**e if sparse else 1)
                               for (v, e), weight in patterns.items())
                assert expected == direct_trace_four(sparse)
    print(f"Trace: even walk patterns for p=1..5 {counts}, "
          f"direct tr(X^4) on {2**10+3**10} sign and sparse matrices")


def identity_shift(a, c):
    return [[x + c*(i == j) for j, x in enumerate(row)]
            for i, row in enumerate(a)]


def inverse(a):
    """Exact elimination for positive definite matrices."""
    n = len(a)
    rows = [[F(x) for x in row] + [F(i == j) for j in range(n)]
            for i, row in enumerate(a)]
    for i in range(n):
        pivot = rows[i][i]
        assert pivot > 0
        rows[i] = [x/pivot for x in rows[i]]
        for j in range(n):
            if i != j and rows[j][i]:
                c = rows[j][i]
                rows[j] = [x-c*y for x, y in zip(rows[j], rows[i])]
    return [row[n:] for row in rows]


def mv(matrix, x):
    return [dot(row, x) for row in matrix]


def sqdiff(x, y):
    assert len(x) == len(y)
    return sum((a-b)**2 for a, b in zip(x, y))


def frob2(a, b):
    assert len(a) == len(b)
    return sum(sqdiff(x, y) for x, y in zip(a, b))


def ridge_family(d, repeats):
    # Store x/sqrt(d), sqrt(d)*b and sqrt(d)*w. All required arithmetic is
    # rational even for nonsquare d. The denominator n never changes.
    n = 4*d*repeats
    m = 1 << (d-1).bit_length()
    signs = [[(-1)**bin(i & j).count("1") for i in range(d)] for j in range(m)]
    columns = list(zip(*signs))
    assert all(dot(v, w) == m*(i == j) for i, v in enumerate(columns)
               for j, w in enumerate(columns))

    def stats(rows):
        a = [[F(0)]*d for _ in range(d)]
        b = [F(0)]*d
        for x, y in rows:
            assert dot(x, x) <= 1 and abs(y) <= 1
            for i, xi in enumerate(x):
                if xi:
                    b[i] += xi*y
                    for j, xj in enumerate(x):
                        if xj:
                            a[i][j] += xi*xj
        return ([[x*F(d, n) for x in row] for row in a], [x*F(d, n) for x in b])

    common = [(tuple(int(i == j) for j in range(d)), y, i)
              for i in range(d) for y in (-1, 1)] * repeats
    variants = [None] + [(i, j) for i in range(d) for j in range(i, d+1)]
    if d != 4:
        variants = [None, (0, 0), (0, d-1), (d-1, d)]
    family = []
    for tag in variants:
        base = []
        for i in range(d):
            x = [F(5*(i == j), 8) + F(tag == (i, j), 32) for j in range(d)]
            y = F((i % 3)-1, 8) + F(tag == (i, d), 4)
            base.extend([(x, y)]*(2*repeats))
        a, b = stats(base)
        for i, row in enumerate(a):
            radius = sum(abs(x) for j, x in enumerate(row) if j != i)
            assert F(1, 8) <= row[i]-radius <= row[i]+radius <= F(1, 4)
        assert len(base) + len(common) == n
        assert stats(base+[(x, y) for x, y, i in common]) == (identity_shift(a, F(1, 2)), b)
        h = identity_shift(a, F(5, 4))
        t = inverse(h)
        g = mv(t, b)
        assert dot(g, g) <= F(d, 36)
        answers = []
        for sigma in signs:
            for tau in (1, -1):
                left = [(x, y) for x, y, i in common if y == tau*sigma[i]]
                assert len(common)-len(left) == n//4
                ar, br = stats(base+left)
                assert identity_shift(ar, 1) == h
                pred = mv(t, br)
                assert mv(h, pred) == br
                assert pred == [u + tau*v/4 for u, v in zip(g, mv(t, sigma))]
                answers.append(pred)
        recovered = [[F(2, m)*sum((answers[2*j][i]-answers[2*j+1][i])*signs[j][l]
                                   for j in range(m)) for l in range(d)] for i in range(d)]
        assert recovered == t
        recovered_g = [sum(coords)/len(answers) for coords in zip(*answers)]
        assert recovered_g == g and mv(inverse(recovered), recovered_g) == b
        family.append((a, g, t, answers))
    for (a, g, t, w), (ap, gp, tp, wp) in combinations(family, 2):
        distance = frob2(w, wp)/(2*m*d)
        assert distance == sqdiff(g, gp)/d + frob2(t, tp)/(16*d)
        assert distance >= sqdiff(g, gp)/d + frob2(a, ap)/(81*d) > 0
    return len(family), len(family)*2*m, len(family)*(len(family)-1)//2


def opening_example():
    """The two-dimensional example is supported on the first coordinate."""
    common = [(1, 1)]*2 + [(1, -1)]*2
    for feature, expected in ((0, F(1, 5)), (1, F(1, 7))):
        rest = [(feature, 0)]*4
        for rows, fit in ((common + rest, 0), (common[:2] + rest, expected)):
            gram = F(sum(x*x for x, _ in rows), 8)
            rhs = F(sum(x*y for x, y in rows), 8)
            assert gram <= 1 and rhs/(1 + gram) == fit


def lower_checks():
    sizes = [(2, 1), (3, 1), (4, 1), (4, 3), (5, 2), (8, 1), (16, 1)]
    trials = [ridge_family(d, rep) for d, rep in sizes]
    datasets, requests, pairs = map(sum, zip(*trials))
    # Rank-one perturbation with the common mean response g=e_1/6.
    h1, h2 = F(11, 8), F(3, 2)
    b_gap = (h2-h1)/6
    for p in range(1, 51):
        d = 1 << p
        delta_sq = (1/h1-1/h2)**2/(16*d)
        assert delta_sq == F(1, 4356*d)
        assert delta_sq/b_gap**2 == F(64, 121*d)
        assert delta_sq >= (h2-h1)**2/(81*d)
    print(f"Probes: {datasets} datasets, {requests} fixed requests, "
          f"{pairs} pair distances, cancellation ratio 64/(121d) checked")


def constant_checks():
    # Check arithmetic of the displayed universal bounds. Here pi < 22/7
    # and 2 < e < 3 only supply elementary upper or lower estimates.
    assert 2*F(22, 7)*3 < 5**2
    assert (5*18)**2*2 < 128**2
    assert F(256**2, 16**3) == 16 and 4*9 < 2**16
    assert 256*128 == 2**15
    assert 2*(160*(2**14+1))**2 < 2**44
    assert 4**6+F(4**8, 3) < 8**6
    assert (2*F(22, 7))**2*8**3/6 <= 2**12
    assert 2*9*16 == 288 and 2*288*4 == 2304
    assert 2*(2304+1) == 4610
    assert 2*32**2*4610+2+256 <= 2**24
    assert 16*2**24 == (2**14)**2
    assert 8 <= 16 and 16*F(1, 4) == 4
    trials = 0
    for d in (2, 3, 4, 5, 8, 12, 16, 31, 32, 64):
        D = d*(d+3)//2
        p = (d-1).bit_length()
        k = isqrt(d-1)+1+p
        assert 2**p >= d and k*k <= 16*d
        assert 9*(d+1) <= 16*d
        # Lower volume and dyadic union bound with square roots cleared.
        assert (4*D)**D >= 4*d**(2*D)
        assert (4**D-2)**2 > 4*D
        for exponent in (0, 1, 2, 5, 16, 31, 63, 128):
            # eps = 2^-exponent. Verify both ceilings including odd D.
            scale_sq = d << (28+exponent)
            s = isqrt(scale_sq-1)+1
            B = (D*exponent+1)//2 + 22*D
            q = 1 << B
            assert (s-1)**2 < scale_sq <= s*s
            assert q >= 128*d and q % 8 == 0
            R_sq = 16*s*s*d
            assert D <= R_sq < q*q
            assert (40**2*R_sq)**D <= q*q*D**D
            assert 2**13*d <= q*q and 16*2**24*d*(1 << exponent) <= s*s
            trials += 1
    print(f"Constants: {trials} exact scale and bit budgets, all arithmetic checks passed")


if __name__ == "__main__":
    frequency_checks()
    direct_state_checks()
    code_checks()
    matrix_checks()
    opening_example()
    lower_checks()
    constant_checks()
    print("PASS: exact one-batch ridge unlearning checks")
