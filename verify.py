#!/usr/bin/env python3
"""Exact finite checks for the one-batch ridge proof. Python 3.9+, stdlib only.

No simulation and no external data. The general inequalities are proved in main.tex.
Run with python3 -I -B verify.py. Optimized mode disables assertions and is rejected.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, gcd, isqrt

if not __debug__:
    raise SystemExit("Assertions are required. Omit -O and -OO.")


def dot(x, y):
    assert len(x) == len(y)
    return sum(a * b for a, b in zip(x, y))


@lru_cache(None)
def coefficients(h):
    """Integer Fourier coefficients of the unnormalized fourth power."""
    counts = {0: 1}
    for _ in range(2):
        nxt = Counter()
        for j, w in counts.items():
            for i in range(h):
                nxt[j+i] += w
        counts = nxt
    a = Counter()
    for i, x in counts.items():
        for j, y in counts.items():
            a[i-j] += x*y
    assert sum(a.values()) == h**4 and 3*a[0] == 2*h**3+h
    assert all(a[-j] == x for j, x in a.items())
    assert set(a) == set(range(-2*(h-1), 2*(h-1)+1))
    return a


def frequency_checks():
    """Compare the full two-center Fourier polynomials, including empty classes."""
    good = 0
    failures = []
    pairs = [(q, q//4) for q in (16, 32, 64, 128, 256)]
    for q, h in pairs + [(16, 5), (13, 5)]:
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
            assert bad == 0 and 4*(h-1) < q
            # Zero Fourier coefficients of sin^2 and sin^4 times the kernel.
            assert 2*a[0]-2*a[1] == 2*h
            assert 6*a[0]-8*a[1]+2*a[2] == 6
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
def scalar_num(center4, coefficient=1, h=4):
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
    check_mass(law, (Q*coefficients(4)[0])**len(COEFF))
    return law


def direct_state_checks():
    # Both factors are off-grid. At the Nyquist collision the laws differ.
    for h in (4, 5):
        after = convolve(scalar_num(1, 1, h), scalar_num(-2, 1, h))
        fresh = convolve(scalar_num(-1, 1, h), scalar_num(0, 1, h))
        assert (after == fresh) == (h == 4)
    rows = [(1, 0, 1), (0, 1, -1), (1, 1, 1), (1, -1, -1),
            (1, 0, 1), (0, 1, 0), (1, 0, -1), (0, 1, 1)]
    assert all(a*a+b*b <= 2 and abs(y) <= 1 for a, b, y in rows)

    def centers4(indices):
        # Toy scale s=2, n=8, so four times the center is the raw sum.
        vals = [(a*a, a*b, b*b, a*y, b*y)
                for a, b, y in (rows[i] for i in sorted(indices))]
        return tuple(sum(row[j] for row in vals) for j in range(len(COEFF)))

    all_rows = set(range(8))
    assert centers4(set()) == (0,)*5
    full = centers4(all_rows)
    assert full[:3] == (5, 0, 5)
    old = compressed_num(full)
    zero = compressed_num((0,)*5)
    denom = (Q*coefficients(4)[0])**5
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

    # Count rows as deletion units. Include the empty retained set.
    def deletion(indices):
        return compressed_num(tuple(-x for x in centers4(indices)))

    def padded(law, times):
        for _ in range(times):
            law = convolve(law, zero)
        return law

    for size in range(2, 9):
        first, second = {0}, set(range(1, size))
        both = first | second
        left = compressed_num(centers4(all_rows-both))
        successive = convolve(convolve(old, deletion(first)), padded(deletion(second), size-2))
        merged = convolve(old, padded(deletion(both), size-1))
        fresh = padded(left, size)
        assert successive == merged == fresh
        check_mass(fresh, denom**(size+1))
    print("Sequences: exact split/merged laws through complete deletion")
    print(f"State law: {total} index pairs ({len(deleted_multisets)} submultisets) "
          f"x {Q} residues, exact off-grid arithmetic, "
          f"wrong sign rejected {wrong_sign}, missing zero draw rejected {missing_zero}")
    poisson_checks(rows)


def poisson_checks(rows):
    # Toy scale s=n=8. Each signed row contribution is an integer rate.
    # For each coordinate, X uses negative mass and Y positive mass.
    n = len(rows)
    jumps = tuple(j for a in COEFF for j in (a, -a))

    def mass(subset):
        rates = [0]*len(jumps)
        for a, b, y in subset:
            for i, x in enumerate((a*a, a*b, b*b, a*y, b*y)):
                rates[2*i + int(x > 0)] += abs(x)
        return rates

    def training(subset):
        rates = mass(subset)
        assert all(x+y <= n for x, y in zip(rates[::2], rates[1::2]))
        return [n-x for x in rates]

    def powers(rates):
        # Compound Poisson law on residues. Entry r is the r-fold
        # convolution of the jump rates, before exp(-sum rates)/r!.
        polys = [[1]+[0]*(Q-1)]
        for _ in range(4):
            last = polys[-1]
            polys.append([sum(x*last[(z-j) % Q] for x, j in zip(rates, jumps))
                          for z in range(Q)])
        return polys

    old = training(rows)
    left = powers(old)
    for mask in range(1 << n):
        deleted = [row for i, row in enumerate(rows) if mask >> i & 1]
        retained = [row for i, row in enumerate(rows) if not (mask >> i & 1)]
        extra, new = mass(deleted), training(retained)
        assert [a+b for a, b in zip(old, extra)] == new
        assert sum(old)+sum(extra) == sum(new)
        for i, (x, y) in enumerate(zip(new[::2], new[1::2])):
            mean = sum((a*a, a*b, b*b, a*t, b*t)[i] for a, b, t in retained)
            assert x-y == mean and x+y <= 2*n
        right, fresh = powers(extra), powers(new)
        for r, law in enumerate(fresh):
            assert sum(law) == sum(new)**r
            for z, weight in enumerate(law):
                assert weight == sum(comb(r, k)*left[k][i]*right[r-k][(z-i) % Q]
                                     for k in range(r+1) for i in range(Q))
    print(f"Poisson: {1 << n} subsets, signed means, residue powers through degree four")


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

    # d=2, D=5. A toy ball centered at (1/2,0,1/2,0,0) of radius sqrt(8).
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
    twice_center = (1, 0, 1, 0, 0)
    for z in product(range(-2, 4), repeat=5):
        if sqdiff([2*x for x in z], twice_center) > 32:
            continue
        assert phi(z) not in decoded
        decoded[phi(z)] = z
        assert phi(tuple(x % q for x in z)) == phi(z)
    assert len(decoded) == 944 < q and decoded[0] == (0,)*5
    print(f"Code: {len(pairs)**2} modular trials, {tested} differences, "
          f"{len(decoded)} lifts, exact collision union bound {union_numerator}/{q}")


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


def opening_example():
    """The two-dimensional example is supported on the first coordinate."""
    common = [(1, 1)]*2 + [(1, -1)]*2
    for feature, expected in ((0, F(1, 5)), (1, F(1, 7))):
        rest = [(feature, 0)]*4
        for rows, fit in ((common + rest, 0), (common[:2] + rest, expected)):
            gram = F(sum(x*x for x, _ in rows), 8)
            rhs = F(sum(x*y for x, y in rows), 8)
            assert gram <= 1 and rhs/(1 + gram) == fit


def layout(d, n, k):
    """Copies per coordinate, active coordinates, and deleted padding."""
    assert n >= 3*d and 1 <= k <= n-2*d
    if k >= d:
        ell = min(k, (n-k)//2)//d
        r = (n-k)//d-ell
        width = d
    else:
        ell, r, width = 1, n//d-2, k
    padding = k-ell*width
    assert ell >= 1 and r >= 1 and 0 <= padding <= n-(2*ell+r)*d
    return ell, r, width, padding


def ridge_family(d, n, k):
    # Use x/sqrt(d), sqrt(d)*b and sqrt(d)*w even for nonsquare d.
    ell, r, width, padding = layout(d, n, k)
    alpha, beta = F(ell*d, n), F(r*d, n)
    zero = ((0,)*d, 0)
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
              for i in range(d) for y in (-1, 1)] * ell
    signs += [[-x for x in s] for s in signs]
    family = []
    tags = [None, (0, 0), (0, d)] + ([(0, d-1)] if d > 1 else [])
    for tag in tags:
        base = []
        for i in range(d):
            x = tuple(F(i == j, 2)+F(tag == (i, j), 8) for j in range(d))
            y = F(1+int(tag == (i, d)), 32)
            base.extend([(x, y)]*r)
        a, b = stats(base)
        for i, row in enumerate(a):
            radius = sum(abs(x) for j, x in enumerate(row) if j != i)
            assert beta/64 <= row[i]-radius <= row[i]+radius <= beta
        assert dot(b, b) <= d*(beta/8)**2
        zeros = n-(2*ell+r)*d
        full = base+[(x, y) for x, y, i in common]+[zero]*zeros
        assert len(full) == n and stats(full) == (identity_shift(a, 2*alpha), b)
        t_full = inverse(identity_shift(a, 1+2*alpha))
        answers = []
        for start in range(d if k < d else 1):
            J = [(start+i) % d for i in range(width)]
            h = identity_shift(a, 1+2*alpha)
            for i in J:
                h[i][i] -= alpha
            t = inverse(h)
            # Verify the restricted resolvent by right multiplication.
            for j in J:
                for i in range(d):
                    assert t[i][j]-alpha*sum(t[i][l]*t_full[l][j] for l in J) == t_full[i][j]
            for sigma in signs:
                left = [(x, y) for x, y, i in common if i not in J or y == sigma[i]]
                kept = base+left+[zero]*(zeros-padding)
                assert len(kept) == n-k
                ar, br = stats(kept)
                assert identity_shift(ar, 1) == h
                pred = mv(t, br)
                assert mv(h, pred) == br
                assert pred == mv(t, [x+(alpha*sigma[i] if i in J else 0)
                                      for i, x in enumerate(b)])
                answers.append(pred)
        g = [sum(z)/len(z) for z in zip(*answers)]
        assert dot(g, g) <= d*(beta/16)**2
        if k >= d:
            assert g == mv(t, b)
            recovered = [[sum(w[i]*sg[j] for w, sg in zip(answers, signs))/(len(signs)*alpha)
                          for j in range(d)] for i in range(d)]
            assert recovered == t
        family.append((a, g, t, answers))
    for (a, g, t, w), (ap, gp, tp, wp) in combinations(family, 2):
        centered = frob2(w, wp)/(len(w)*d) - sqdiff(g, gp)/d
        if k >= d:
            assert centered == alpha**2*frob2(t, tp)/d
        else:
            assert centered >= alpha**2*k*frob2(a, ap)/(16*d*d)
    return len(family)*len(answers)


def lower_checks():
    sizes = [(1, 3, 1), (1, 7, 1), (2, 6, 1), (2, 8, 2), (3, 12, 3),
             (3, 15, 1), (3, 15, 2), (3, 19, 4), (4, 17, 3), (4, 22, 14),
             (5, 39, 9), (5, 40, 10), (8, 32, 8)]
    total = sum(ridge_family(*args) for args in sizes)
    for d in range(1, 19):
        h1, h2 = F(11, 8), F(3, 2)
        assert (h2-h1)/32 == F(1, 256)
        assert (1/h1-1/h2)**2/(16*d) == F(1, 4356*d)
        for n in range(3*d, 12*d+1):
            for k in range(1, n-2*d+1):
                ell, r, _, _ = layout(d, n, k)
                alpha, beta = F(ell*d, n), F(r*d, n)
                assert 2*alpha+beta <= 1
                assert (1+alpha+beta/64)*(1+alpha+beta) <= F(291, 128)
                if n >= 4*d and k == n//4:
                    assert k >= d and ell == n//(4*d) and r >= 2*ell
                    assert alpha*beta >= F(1, 16)
                    if n % (4*d) == 0:
                        assert alpha*beta == F(1, 8)
    print(f"Responses: {total} retained fits, dense and sparse requests, padding and volume")


def cutoff_checks():
    # Diagonalize perturbations of H=diag(1,2) in rational bases.
    # The sum of the squared entries bounds the directional second moment.
    H = ((1, 0), (0, 2))
    target = (F(3, 10), F(2, 5))
    b = mv(H, target)
    samples = []
    for sn, cs in ((F(0), F(1)), (F(3, 5), F(4, 5)), (F(12, 13), F(-5, 13))):
        basis = ((cs, sn), (-sn, cs))
        for low in (F(-2), F(0), F(2, 3)-F(1, 100), F(2, 3), F(1)):
            eig = (low, F(2))
            mat = [[sum(a*x[i]*x[j] for a, x in zip(eig, basis))
                    for j in range(2)] for i in range(2)]
            e = (F(1, 20), F(-1, 20))
            rhs = [x+y for x, y in zip(b, e)]
            fit = [sum(dot(x, rhs)*x[j]/a for a, x in zip(eig, basis) if a >= F(2, 3))
                   for j in range(2)]
            discarded = sum(dot(x, target)**2 for a, x in zip(eig, basis) if a < F(2, 3))
            err = sqdiff(fit, target)
            residual = sqdiff(rhs, mv(mat, target))
            assert 0 <= err-discarded <= F(9, 4)*residual
            assert (discarded == 0) == (low >= F(2, 3))
            samples.append((err, discarded, frob2(mat, H)+dot(e, e)))
    err, discarded, delta2 = map(sum, zip(*samples))
    assert discarded <= F(9, 4)*delta2 and err <= F(81, 16)*delta2
    # Uniformly erase one coordinate of I. Directional noise is 1/d
    # although the operator norm is one on every outcome.
    for d in (2, 4, 16, 128):
        w = [F(1, 2)] + [F(0)]*(d-1)
        cutoff_error = sum(t*t for t in w)/d
        assert cutoff_error == F(1, 4*d)
        assert dot(w, w) == d*cutoff_error
    print("Cutoff: rational eigenspaces, boundary inclusion and single-coordinate losses")


def path_checks():
    # A lazy counter with a nonlinear readout. Enumerate paths without
    # conditioning the drift on a future crossing.
    m, p, u = 5, F(99999, 100000), F(1, 40)
    f = [j*u+F((-1)**j, 100000) for j in range(2*m+1)]

    def advance(g):
        return [(1-p)*x+p*y for x, y in zip(g, g[1:])] + [g[-1]]

    def erase(path):
        simple = []
        for z in path:
            if z in simple:
                simple = simple[:simple.index(z)+1]
            else:
                simple.append(z)
        assert simple[0] == path[0] and simple[-1] == path[-1]
        assert len(simple) == len(set(simple))
        return simple

    def cost(path):
        return sum((h[x]-h[y])**2 for x, y in zip(path, path[1:]))

    powers = [f]
    for _ in range(m):
        powers.append(advance(powers[-1]))
    a = max(sum(comb(j, i)*p**i*(1-p)**(j-i)*(f[i]-j*u)**2
                for i in range(j+1)) for j in range(2*m+1))
    h = [sum(g[z]-i*u for i, g in enumerate(powers[:-1]))/m for z in range(2*m+1)]
    drift = [(y-x)/m-u for x, y in zip(f, powers[-1])]
    assert drift == [x-y-u for x, y in zip(advance(h), h)]
    assert 40*a < F(1, 64)**2
    # A separate walk with a positive-energy cycle and a self-loop.
    walk = [0, 1, 2, 3, 1, 1, 4]
    assert erase(walk) == [0, 1, 4] and cost(erase(walk)) < cost(walk)
    shortened = 0
    stopped = energy = crossed = total = good = F(0)
    for bits in product((0, 1), repeat=m):
        w = p**sum(bits)*(1-p)**(m-sum(bits))
        path = [0]
        for bit in bits:
            path.append(path[-1]+bit)
        errors = [h[z]-j*u for j, z in enumerate(path)]
        hit = next((j for j, e in enumerate(errors) if e*e >= 40*a), m+1)
        tau = min(hit, m)
        inc = sum((y-x)**2 for x, y in zip(errors, errors[1:]))
        stopped += w*(errors[tau]**2-errors[0]**2
                      -sum(2*errors[j]*drift[path[j]]+(errors[j+1]-errors[j])**2
                           for j in range(tau)))
        energy += w*inc
        crossed += w*(hit <= m)
        total += w
        simple = erase(path)
        shortened += len(simple) < len(path)
        assert cost(simple) <= cost(path)
        assert (h[path[-1]]-h[path[0]])**2 <= (len(simple)-1)*cost(simple)
        if hit > m and inc <= 20*a:
            good += w
            assert cost(simple) <= 40*a+F(2, m)
            assert F(1, 32)**2 <= (len(simple)-1)*(40*a+F(2, m))
    assert shortened == 2**m-1
    assert total == 1 and stopped == 0 and energy <= 5*a
    assert 0 < crossed <= F(1, 4) and good >= F(1, 2)
    print("Paths: exact stopped drift, squared increments and loop erasure")


def constant_checks():
    assert 2*F(22, 7)*F(11, 4) < F(42, 10)**2
    assert F(63, 128)*F(5, 12)/F(291, 128) >= F(9, 100)
    assert F(63, 128)*F(5, 12)/4 >= F(1, 20)
    assert F(9, 1600)**2 > F(2, 256**2) and F(9, 800)**2 > F(2, 128**2)
    for d in (6, 7, 8):
        # Square (2+4/5 sqrt(2/d)) <= 12/5 sqrt(1+1/d-2/d^2).
        gap = F(144, 25)*(1+F(1, d)-F(2, d*d))-4-F(32, 25*d)
        assert gap > 0 and gap*gap >= F(16, 5)**2*F(2, d)
    assert 13**2*2 < F(43, 10)**4
    assert F(42, 10)*(13+F(43, 20)) < 64
    assert F(22, 7)**4/48 < 3
    assert (12+F(27, 1024))/F(98, 10) < F(123, 100)
    assert F(22, 7)*F(123, 100) < 4
    assert F(9, 4)*F(5, 4)+F(9, 4) == F(81, 16)
    assert F(81, 160)+F(2, 5) == F(29, 32) < 1
    # Tube radius, path length, and transverse volume in Theorem 10.
    assert 8*(64**2+34**2) == 42016
    assert F(42016, 2**33) <= F(1, 163840)
    assert 40*F(1, 163840) == F(1, 64)**2
    assert 9*40*42016 <= 2**24
    assert 40960*(42016+16) <= 2**31
    assert F(5*63, 12*128*4) >= F(3, 64)
    for d in range(1, 101):
        D = d*(d+3)//2
        assert F(3, 2)**(d+1) >= d
        assert 5*D+13*(D-1)+31 <= 27*D and 33*(D+1) <= 54*D
        for n in (8*d, 16*d-1, 16*d, 31*d+1, 81*d):
            m = n//(8*d)
            alpha = F(m*d, n)
            assert F(1, 16) <= alpha <= F(1, 8)
            for j in range(2*m+1):
                assert (3*alpha-F(j*d, n)) == F((2*m-j+m)*d, n)
    trials = 0
    for d in (1, 2, 3, 4, 5, 8, 12, 16, 31, 32, 64):
        D = d*(d+3)//2
        assert 13**4*D**2 <= (13**2*2)**D
        assert F(25*d)*(F(d, 4)+1) <= 16*D
        for exponent in (0, 1, 2, 5, 16, 31, 63, 128):
            eps = F(1, 1 << exponent)
            eta = eps**2/(16*d)
            s = 20*d/eps
            assert s*s*eta == 25*d and 2*d/s == eps/10
            assert 8*s*eta/25 == 2*eps/5
            assert (1/eta)**D == 2**(4*D)*(d/eps**2)**D
            B = (D*exponent+1)//2+6*D
            q = 1 << B
            assert q % 4 == 0 and q//4 >= 1024
            assert q*q >= (64**2 << exponent)**D
            assert 64*(d+1)*25 <= q*q
            assert 13**2*D*(1 << exponent) < q*q
            for J in (1, 2, 4, 16, 63, 255):
                # Ceiling of D/2 log2(C/epsilon), using the exact rational power.
                num = ((J+1) << exponent)**D
                den = 1 << D
                extra = ((num-1).bit_length()-D+1)//2
                assert (den << (2*extra)) >= num
                assert extra == 0 or (den << (2*extra-2)) < num
                q_seq = 1 << (extra+6*D)
                assert 1600*(J+1)*(d+1) <= 2*q_seq*q_seq
            trials += 1
    print(f"Constants: {trials} exact bit budgets, moment and loss bounds")


if __name__ == "__main__":
    frequency_checks()
    direct_state_checks()
    code_checks()
    opening_example()
    lower_checks()
    cutoff_checks()
    path_checks()
    constant_checks()
    print("PASS: exact one-batch ridge unlearning checks")
