import numpy as np
from numpy.linalg import LinAlgError
import scipy
from scipy.linalg import cho_factor, cho_solve
from datetime import datetime
from collections import defaultdict
from time import perf_counter


class LineSearchTool(object):
    """
    Line search tool for adaptively tuning the step size of the algorithm.

    method : String containing 'Wolfe', 'Armijo' or 'Constant'
        Method of tuning step-size.
        Must be be one of the following strings:
            - 'Wolfe' -- enforce strong Wolfe conditions;
            - 'Armijo" -- adaptive Armijo rule;
            - 'Constant' -- constant step size.
    kwargs :
        Additional parameters of line_search method:

        If method == 'Wolfe':
            c1, c2 : Constants for strong Wolfe conditions
            alpha_0 : Starting point for the backtracking procedure
                to be used in Armijo method in case of failure of Wolfe method.
        If method == 'Armijo':
            c1 : Constant for Armijo rule
            alpha_0 : Starting point for the backtracking procedure.
        If method == 'Constant':
            c : The step size which is returned on every step.
    """
    def __init__(self, method='Wolfe', **kwargs):
        self._method = method
        if self._method == 'Wolfe':
            self.c1 = kwargs.get('c1', 1e-4)
            self.c2 = kwargs.get('c2', 0.9)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Armijo':
            self.c1 = kwargs.get('c1', 1e-4)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Constant':
            self.c = kwargs.get('c', 1.0)
        else:
            raise ValueError('Unknown method {}'.format(method))

    @staticmethod
    def _unpack_alpha(result):
        # scipy returns an object with .alpha in new versions and a tuple in old ones
        if result is None:
            return None
        alpha = getattr(result, 'alpha', None)
        if alpha is None:
            try:
                alpha = result[0]
            except (TypeError, IndexError, KeyError):
                return None
        return alpha

    def _armijo(self, oracle, x_k, d_k, alpha_0, max_backtracking=1000):
        phi_0 = oracle.func_directional(x_k, d_k, 0.0)
        derphi_0 = oracle.grad_directional(x_k, d_k, 0.0)
        if derphi_0 >= 0:
            return None
        alpha = alpha_0
        for _ in range(max_backtracking):
            if alpha <= 0 or not np.isfinite(alpha):
                return None
            phi_alpha = oracle.func_directional(x_k, d_k, alpha)
            if np.isfinite(phi_alpha) and phi_alpha <= phi_0 + self.c1 * alpha * derphi_0:
                return alpha
            alpha /= 2.0
        return None

    def line_search(self, oracle, x_k, d_k, previous_alpha=None):
        """
        Finds the step size alpha for a given starting point x_k
        and for a given search direction d_k that satisfies necessary
        conditions for phi(alpha) = oracle.func(x_k + alpha * d_k).

        Parameters
        ----------
        oracle : BaseSmoothOracle-descendant object
            Oracle with .func_directional() and .grad_directional() methods implemented for computing
            function values and its directional derivatives.
        x_k : np.array
            Starting point
        d_k : np.array
            Search direction
        previous_alpha : float or None
            Starting point to use instead of self.alpha_0 to keep the progress from
             previous steps. If None, self.alpha_0, is used as a starting point.

        Returns
        -------
        alpha : float or None if failure
            Chosen step size
        """
        if self._method == 'Constant':
            return self.c

        if self._method == 'Armijo':
            alpha_0 = self.alpha_0 if previous_alpha is None else previous_alpha
            return self._armijo(oracle, x_k, d_k, alpha_0)

        result = scipy.optimize.line_search(oracle.func, oracle.grad, x_k, d_k,
                                            c1=self.c1, c2=self.c2)
        alpha = self._unpack_alpha(result)
        if alpha is not None and np.isfinite(alpha) and alpha > 0:
            return alpha
        # scipy may fail to converge -- fall back to the Armijo rule
        alpha_0 = self.alpha_0 if previous_alpha is None else previous_alpha
        return self._armijo(oracle, x_k, d_k, alpha_0)


def _is_bad(value):
    if value is None:
        return True
    try:
        return not np.all(np.isfinite(value))
    except TypeError:
        return True


def _update_history(history, start_time, x_k, f_k, g_k):
    history['time'].append(perf_counter() - start_time)
    history['func'].append(f_k)
    history['grad_norm'].append(np.linalg.norm(g_k))
    if x_k.size <= 2:
        history['x'].append(np.copy(x_k))


def gradient_descent(oracle, x_0, tolerance=1e-5, max_iter=10000,
                     line_search_options=None, trace=False, display=False):
    """
    Gradien descent optimization method.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func(), .grad() and .hess() methods implemented for computing
        function value, its gradient and Hessian respectively.
    x_0 : np.array
        Starting point for optimization algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict or None
        Dictionary with line search options, e.g. {'method': 'Armijo', 'c1': 1e-4}.
        See LineSearchTool class for details.
    trace : bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.
    display : bool
        If True, debug information is displayed during optimization.
        Printing format and is up to a student and is not checked in any way.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        "success" or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
                the stopping criterion.
            - 'computational_error': in case of getting Infinity or None value during the computations.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['time'] : list of floats, containing time in seconds passed from the start of the method
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2

    Example:
    --------
    >> oracle = QuadraticOracle(np.eye(5), np.arange(5))
    >> x_opt, message, history = gradient_descent(oracle, np.zeros(5), line_search_options={'method': 'Armijo', 'c1': 1e-4})
    >> print('Found optimal point: {}'.format(x_opt))
       Found optimal point: [ 0.  1.  2.  3.  4.]
    """
    history = defaultdict(list) if trace else None
    if line_search_options is None:
        line_search_options = {}
    line_search_tool = LineSearchTool(**line_search_options)

    start_time = perf_counter()
    x_k = np.copy(np.asarray(x_0, dtype=np.float64))

    f_k = oracle.func(x_k)
    g_k = oracle.grad(x_k)
    if _is_bad(f_k) or _is_bad(g_k):
        return x_k, 'computational_error', history
    if trace:
        _update_history(history, start_time, x_k, f_k, g_k)

    grad_norm_0_sq = np.dot(g_k, g_k)
    alpha_k = None

    for it in range(max_iter):
        if not _is_bad(g_k) and np.dot(g_k, g_k) <= tolerance * grad_norm_0_sq:
            if display:
                print('Iteration {:5d}: converged, f = {:.10f}, ||g|| = {:.3e}'
                      .format(it, f_k, np.linalg.norm(g_k)))
            return x_k, 'success', history

        d_k = -g_k
        # adaptive step size: backtracking starts from 2 * alpha_{k-1}
        previous_alpha = None if alpha_k is None else 2.0 * alpha_k
        alpha_k = line_search_tool.line_search(oracle, x_k, d_k, previous_alpha)
        if _is_bad(alpha_k):
            return x_k, 'computational_error', history

        x_k = x_k + alpha_k * d_k
        f_k = oracle.func(x_k)
        g_k = oracle.grad(x_k)
        if _is_bad(f_k) or _is_bad(g_k):
            return x_k, 'computational_error', history
        if trace:
            _update_history(history, start_time, x_k, f_k, g_k)
        if display:
            print('Iteration {:5d}: f = {:.10f}, ||g|| = {:.3e}, alpha = {:.3e}'
                  .format(it + 1, f_k, np.linalg.norm(g_k), alpha_k))

    if not _is_bad(g_k) and np.dot(g_k, g_k) <= tolerance * grad_norm_0_sq:
        return x_k, 'success', history
    return x_k, 'iterations_exceeded', history


def newton(oracle, x_0, tolerance=1e-5, max_iter=100,
           line_search_options=None, trace=False, display=False):
    """
    Newton's optimization method.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func(), .grad() and .hess() methods implemented for computing
        function value, its gradient and Hessian respectively. If the Hessian
        returned by the oracle is not positive-definite method stops with message="newton_direction_error"
    x_0 : np.array
        Starting point for optimization algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict or None
        Dictionary with line search options, e.g. {'method': 'Armijo', 'c1': 1e-4}.
        See LineSearchTool class for details.
    trace : bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.
    display : bool
        If True, debug information is displayed during optimization.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        'success' or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
                the stopping criterion.
            - 'newton_direction_error': in case of failure of solving linear system with Hessian matrix (e.g. non-invertible matrix).
            - 'computational_error': in case of getting Infinity or None value during the computations.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['time'] : list of floats, containing time passed from the start of the method
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2

    Example:
    --------
    >> oracle = QuadraticOracle(np.eye(5), np.arange(5))
    >> x_opt, message, history = newton(oracle, np.zeros(5), line_search_options={'method': 'Constant', 'c': 1.0})
    >> print('Found optimal point: {}'.format(x_opt))
       Found optimal point: [ 0.  1.  2.  3.  4.]
    """
    history = defaultdict(list) if trace else None
    if line_search_options is None:
        line_search_options = {}
    line_search_tool = LineSearchTool(**line_search_options)

    start_time = perf_counter()
    x_k = np.copy(np.asarray(x_0, dtype=np.float64))

    f_k = oracle.func(x_k)
    g_k = oracle.grad(x_k)
    if _is_bad(f_k) or _is_bad(g_k):
        return x_k, 'computational_error', history
    if trace:
        _update_history(history, start_time, x_k, f_k, g_k)

    grad_norm_0_sq = np.dot(g_k, g_k)

    for it in range(max_iter):
        if not _is_bad(g_k) and np.dot(g_k, g_k) <= tolerance * grad_norm_0_sq:
            if display:
                print('Iteration {:5d}: converged, f = {:.10f}, ||g|| = {:.3e}'
                      .format(it, f_k, np.linalg.norm(g_k)))
            return x_k, 'success', history

        H_k = oracle.hess(x_k)
        if scipy.sparse.issparse(H_k):
            H_k = H_k.toarray()
        H_k = np.atleast_2d(np.asarray(H_k, dtype=np.float64))
        if _is_bad(H_k):
            return x_k, 'computational_error', history
        try:
            cho = cho_factor(H_k)
            d_k = -cho_solve(cho, g_k)
        except (LinAlgError, ValueError):
            return x_k, 'newton_direction_error', history
        if _is_bad(d_k):
            return x_k, 'newton_direction_error', history

        # the step is looked for from alpha = 1
        alpha_k = line_search_tool.line_search(oracle, x_k, d_k)
        if _is_bad(alpha_k):
            return x_k, 'computational_error', history

        x_k = x_k + alpha_k * d_k
        f_k = oracle.func(x_k)
        g_k = oracle.grad(x_k)
        if _is_bad(f_k) or _is_bad(g_k):
            return x_k, 'computational_error', history
        if trace:
            _update_history(history, start_time, x_k, f_k, g_k)
        if display:
            print('Iteration {:5d}: f = {:.10f}, ||g|| = {:.3e}, alpha = {:.3e}'
                  .format(it + 1, f_k, np.linalg.norm(g_k), alpha_k))

    if not _is_bad(g_k) and np.dot(g_k, g_k) <= tolerance * grad_norm_0_sq:
        return x_k, 'success', history
    return x_k, 'iterations_exceeded', history
