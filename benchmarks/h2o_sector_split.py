"""Conserve both operators within specified spin-count blocks."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import block_diag, coo_matrix
from scipy.sparse.linalg import LinearOperator, cg, splu


def sector_basis(n=10, alpha=3, beta=3):
    if n % 2 or not (0 <= alpha <= n//2 and 0 <= beta <= n//2):
        raise ValueError("invalid interleaved sector")
    mask = ((1 << n)-1)//3
    return np.array([b for b in range(1 << n)
                     if (b & mask).bit_count() == beta and (b & (mask << 1)).bit_count() == alpha])


def restrictions(words, n=10, sectors=None):
    """Orthonormal row basis, separated by input-to-output XOR mask."""
    p = (np.asarray(words)[:, None] >> (2*np.arange(n))) & 3
    bits = 1 << np.arange(n-1, -1, -1)
    x = ((p == 1) | (p == 2)) @ bits
    z = ((p == 2) | (p == 3)) @ bits
    phase = 1j**(p == 2).sum(1)
    if sectors is None:
        sectors = [sector_basis()]
    pop = np.array([i.bit_count() for i in range(1 << n)])
    order, blocks = [], []
    for flip in np.unique(x):
        i = np.flatnonzero(x == flip)
        inputs = np.concatenate([b[np.isin(b ^ flip, b) & (b <= (b ^ flip))] for b in sectors])
        parity = pop[inputs[:, None] & z[i]] % 2
        m = (1.-2*parity)*phase[i]
        _, values, vt = np.linalg.svd(np.vstack([m.real, m.imag]), full_matrices=False)
        order.extend(i)
        blocks.append(vt[values > 1e-10])
    blocks[0] = coo_matrix(blocks[0])
    return block_diag(blocks, format="csr")[:, np.argsort(order)]


def projected_matrix(words, target, n=10, basis=None):
    """Independent action on *all* sector inputs by single-site Pauli factors."""
    if basis is None:
        basis = sector_basis()
    back = np.full(1 << n, -1)
    back[basis] = np.arange(len(basis))
    out = np.zeros((len(basis), len(basis), target.shape[1]), complex)
    codes = np.asarray(words)
    for j, b in enumerate(basis):
        dest = np.full(len(words), b)
        phase = np.ones(len(words), complex)
        for q in range(n):
            bit = 1 << (n-1-q)
            letter = (codes >> (2*q)) & 3
            sign = -1 if b & bit else 1
            phase *= np.array([1, 1, 1j*sign, sign])[letter]
            dest ^= np.array([0, bit, bit, 0])[letter]
        keep = back[dest] >= 0
        np.add.at(out[:, j], back[dest[keep]], phase[keep, None]*target[keep])
    return out


def aggregate(idx, weights, size):
    total = np.zeros((size, 2))
    np.add.at(total, np.concatenate(idx), np.vstack(weights))
    return total


class SectorSplit:
    """Dual solve with block shot precision and a low-rank calibration update."""

    def __init__(self, idx, moments, penalty, restriction):
        cov, jac, widths, variances = moments
        self.a = restriction
        self.index = np.concatenate(idx)
        self.cuts = np.cumsum(list(map(len, idx)))[:-1]
        self.u = np.vstack(jac)*np.sqrt(variances)
        self.precision = []
        for c, width, ridge in zip(cov, widths, penalty, strict=True):
            q = c.copy()
            q.flat[::len(q)+1] += ridge*np.maximum(1., (width/2)**2)
            self.precision.append(cho_solve(cho_factor(q), np.eye(len(q))))
        self.idx = idx
        self.j = np.split(self.u, self.cuts)

    def solve(self, target, counts):
        # D is inverse shot cost, U is the calibration Jacobian scaled by SE.
        # Contract D and DU to word space before iterating in the smaller dual.
        size = len(target)
        du = np.vstack([n*(p @ j) for n, p, j in
                        zip(counts, self.precision, self.j, strict=True)])
        v = np.zeros((size, self.u.shape[1]))
        np.add.at(v, self.index, du)
        factor = cho_factor(np.eye(v.shape[1])+self.u.T @ du)
        rows = np.concatenate([np.repeat(i, len(i)) for i in self.idx]).astype(np.int32)
        cols = np.concatenate([np.tile(i, len(i)) for i in self.idx]).astype(np.int32)
        values = np.concatenate([n*p.ravel() for n, p in zip(counts, self.precision, strict=True)])
        b = coo_matrix((values, (rows, cols)), shape=(size, size)).tocsr()
        del rows, cols, values
        a = self.a
        at = a.T.tocsr()
        av = a @ v
        correction = cho_solve(factor, av.T)
        pre = (a.multiply(b.diagonal()) @ at).tocsc()
        # The preconditioner separates into small flip-mask blocks.
        lu = splu(pre)
        mat = LinearOperator(pre.shape, matvec=lambda x: a @ (b @ (at @ x))-av @ (correction @ x),
                             dtype=float)
        precond = LinearOperator(pre.shape, matvec=lu.solve, dtype=float)
        solutions, iterations = [], []
        for rhs in (a @ target).T:
            steps = []
            y, info = cg(mat, rhs, M=precond, rtol=1e-10, atol=1e-14, maxiter=3000,
                         callback=lambda _: steps.append(1))
            if info != 0:
                raise ArithmeticError(f"sector CG did not converge ({info})")
            solutions.append(y)
            iterations.append(len(steps))
        dual = np.column_stack(solutions)
        unscaled = (at @ dual)[self.index] - self.u @ (correction @ dual)
        weights = [n*(p @ t) for n, p, t in zip(counts, self.precision,
                                                  np.split(unscaled, self.cuts), strict=True)]
        err = aggregate(self.idx, weights, size)-target
        defect = float(np.max(np.abs(a @ err)))
        if defect >= 1e-8:
            raise ArithmeticError("sector constraints failed")
        return weights, dict(iterations=iterations, defect=defect)
