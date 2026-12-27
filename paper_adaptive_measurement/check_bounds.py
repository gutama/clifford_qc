"""Deterministic regression checks for the two analytic statements in the paper.

These synthetic examples test algebra. They do not supply pilot confidence radii.
"""
import numpy as np
from scipy.linalg import eigh

if not __debug__:
    raise RuntimeError("Run without -O to enable the verification checks")
rng = np.random.default_rng(12027)
centers = np.random.default_rng(241)
branches = [0, 0]
for _ in range(1000):
    p, b = rng.dirichlet(np.ones(7)), rng.uniform(size=7)
    q = b/b.sum()
    np.testing.assert_allclose((b**2/p).sum(), b.sum()**2*(1+((q-p)**2/p).sum()))
    x = p[0]
    constrained = b[0]**2/x + b[1:].sum()**2/(1-x)
    np.testing.assert_allclose(constrained-b.sum()**2,
                               b.sum()**2*(x-q[0])**2/(x*(1-x)),atol=1e-10)
    n = int(rng.integers(2, 10))
    def hermitian():
        m = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        return (m+m.conj().T)/2
    h = hermitian()
    m = hermitian()
    s = np.eye(n)+m@m/n
    scale = 10**rng.uniform(-5,-0.15)
    dh, ds = scale*hermitian(), .05*scale*hermitian()
    assert np.linalg.eigvalsh(s+ds)[0]>0
    e, v = eigh(h+dh,s+ds)
    a = v[:,0]
    true = eigh(h,s,eigvals_only=True)[0]
    excess = ((a.conj()@h@a)/(a.conj()@s@a)).real - true
    ell = np.linalg.eigvalsh(s+ds)[0] - np.linalg.norm(ds,2)
    assert ell>0
    for center in (0.0, centers.normal()):
        eps = np.linalg.norm(dh - center * ds, 2)
        delta = (eps + abs(e[:2] - center) * np.linalg.norm(ds, 2)) / ell
        gap = e[1] - e[0] - delta.sum()
        bound = 2 * delta[0]
        if gap > 0:
            bound = min(bound, delta[0]**2 / gap)
        branches[int(gap > 0)] += 1
        assert -1e-10 <= excess <= bound + 1e-10
assert min(branches)>100
print('Verified 1,000 allocation and matrix examples. Gap branches:',branches)
