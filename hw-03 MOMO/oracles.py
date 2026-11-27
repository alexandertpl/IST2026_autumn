import numpy as np
import scipy
from scipy.special import expit


class BaseSmoothOracle(object):
    """
    Base class for implementation of oracles.
    """
    def func(self, x):
        """
        Computes the value of function at point x.
        """
        raise NotImplementedError('Func oracle is not implemented.')

    def grad(self, x):
        """
        Computes the gradient at point x.
        """
        raise NotImplementedError('Grad oracle is not implemented.')

    def hess(self, x):
        """
        Computes the Hessian matrix at point x.
        """
        raise NotImplementedError('Hessian oracle is not implemented.')

    def func_directional(self, x, d, alpha):
        """
        Computes phi(alpha) = f(x + alpha*d).
        """
        return np.squeeze(self.func(x + alpha * d))

    def grad_directional(self, x, d, alpha):
        """
        Computes phi'(alpha) = (f(x + alpha*d))'_{alpha}
        """
        return np.squeeze(self.grad(x + alpha * d).dot(d))


class QuadraticOracle(BaseSmoothOracle):
    """
    Oracle for quadratic function:
       func(x) = 1/2 x^TAx - b^Tx.
    """

    def __init__(self, A, b):
        if not scipy.sparse.isspmatrix_dia(A) and not np.allclose(A, A.T):
            raise ValueError('A should be a symmetric matrix.')
        self.A = A
        self.b = b

    def func(self, x):
        return 0.5 * np.dot(self.A.dot(x), x) - self.b.dot(x)

    def grad(self, x):
        return self.A.dot(x) - self.b

    def hess(self, x):
        return self.A


class LogRegL2Oracle(BaseSmoothOracle):
    """
    Oracle for logistic regression with l2 regularization:
         func(x) = 1/m sum_i log(1 + exp(-b_i * a_i^T x)) + regcoef / 2 ||x||_2^2.

    Parameters
    ----------
        A : np.array or scipy.sparse.csr_matrix of shape (m, n)
            Feature matrix (training sample).
        b : np.array of shape (m,)
            Labels vector with values in {-1, 1}.
        regcoef : float
            Regularization coefficient.
    """
    def __init__(self, A, b, regcoef):
        self.A = A
        self.b = b
        self.regcoef = regcoef
        self._m = A.shape[0]

    def _margins(self, x):
        return self.b * self.A.dot(x)

    def func(self, x):
        z = self._margins(x)
        return np.logaddexp(0.0, -z).sum() / self._m + 0.5 * self.regcoef * np.dot(x, x)

    def grad(self, x):
        z = self._margins(x)
        return -self.A.T.dot(self.b * expit(-z)) / self._m + self.regcoef * x

    def hess(self, x):
        z = self._margins(x)
        sigma_neg = expit(-z)
        s = sigma_neg * (1.0 - sigma_neg)
        n = self.A.shape[1]
        if scipy.sparse.issparse(self.A):
            weighted = self.A.multiply(s[:, None])
            H = self.A.T.dot(weighted) / self._m
            if scipy.sparse.issparse(H):
                H = H.toarray()
        else:
            H = self.A.T.dot(self.A * s[:, None]) / self._m
        # dense ndarray is required by the Newton method
        return np.asarray(H, dtype=np.float64) + self.regcoef * np.eye(n)


def grad_finite_diff(func, x, eps=1e-8):
    """
    Returns approximation of the gradient using finite differences:
        result_i := (f(x + eps * e_i) - f(x)) / eps,
        where e_i are coordinate vectors:
        e_i = (0, 0, ..., 0, 1, 0, ..., 0)
                          >> i <<
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    fx = func(x)
    result = np.zeros(n)
    for i in range(n):
        e_i = np.zeros(n)
        e_i[i] = eps
        result[i] = (func(x + e_i) - fx) / eps
    return result


def hess_finite_diff(func, x, eps=1e-5):
    """
    Returns approximation of the Hessian using finite differences:
        result_{ij} := (f(x + eps * e_i + eps * e_j)
                               - f(x + eps * e_i)
                               - f(x + eps * e_j)
                               + f(x)) / eps^2,
        where e_i are coordinate vectors:
        e_i = (0, 0, ..., 0, 1, 0, ..., 0)
                          >> i <<
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    fx = func(x)
    increments = np.eye(n) * eps
    f_plus = np.array([func(x + e_i) for e_i in increments])

    result = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            val = (func(x + increments[i] + increments[j])
                   - f_plus[i] - f_plus[j] + fx) / eps ** 2
            result[i, j] = val
            result[j, i] = val
    return result
