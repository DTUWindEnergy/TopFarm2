"""General-purpose utilities for TopFarm."""
import numpy as np
import matplotlib.pyplot as plt
from numpy import newaxis as na
import multiprocessing
import threading
import time
from tqdm import tqdm
# from openmdao.core.explicitcomponent import ExplicitComponent
# import topfarm
from abc import abstractmethod, ABC
from scipy.special import gamma
from scipy.optimize import fsolve
from scipy import sparse
from scipy.spatial import cKDTree
import pandas as pd
import numbers


def _neighbourhood_mean_matrix(x, y, radius):
    """Sparse matrix that replaces each value at the points (x, y) with the mean over all points within
    horizontal distance radius of it, the point itself included"""
    n = len(x)
    # the slack keeps points at exactly radius (e.g. on a grid) whose distance rounds to slightly more
    i, j = cKDTree(np.column_stack([x, y])).query_pairs(radius * (1 + 1e-9), output_type='ndarray').T
    rows = np.concatenate([i, j, np.arange(n)])
    cols = np.concatenate([j, i, np.arange(n)])
    neighbours = sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n))
    return sparse.diags(1 / np.bincount(rows, minlength=n)) @ neighbours


def smart_start(XX, YY, ZZ, N_WT, min_space, radius=None, random_pct=0, plot=False, seed=None, types=None,
                show_progress=True, candidates=None):
    """Places N_WT turbines one at a time on the points (XX, YY) where ZZ is highest, each at least
    min_space from the turbines placed before.

    Parameters
    ----------
    XX : array_like
        x coordinates
    YY : array_like
        y coordinates
    ZZ : array_like or callable
        Values at (XX, YY) of the desired variable, e.g. the AEP or wind speed, or a function that gives them:
        ZZ(x, y, xs, ys) for the points (x, y) after turbines at (xs, ys), and with types
        ZZ(x, y, xs, ys, t, ts) for a turbine of type t after turbines of types ts.
    N_WT : integer
        number of wind turbines
    min_space: float
        minimum space between turbines
    radius : float or None
        if given, the map is smoothed before each turbine is placed: the value of each point is replaced
        by the mean over all points within horizontal distance radius (e.g. the rotor radius, so that a
        turbine isn't placed on a narrow peak of the map), including points where no turbine can be placed
        (near placed turbines or outside the candidates), since they are part of each point's surroundings.
        When using ``candidates`` (or ``TopFarmProblem.smart_start``), provide a grid extending at least
        ``radius`` outside the boundary (e.g. from a ``radius``-buffered bounding box) so boundary
        candidates have their full neighbourhood within the grid
    random_pct : float
        select by random position of the <random_pct> best points
    plot : boolean
        if True, each step is plotted in new figure
    types : array_like of integers or None
        list of turbine type numbers e.g. types = [0, 1, 2, 3] for 4 different types. ZZ and min_space
        should also have type dimension. if ZZ is callable it should be callable with type argument.
    candidates : array_like of bool or None
        the points where turbines may be placed, e.g. those inside the boundary; all points if None.
        The others still count in the averages over radius.

    Returns
    -------
    Positions where the aep or wsp is highest, while
    respecting the minimum spacing requirement.

    Notes
    -----
    XX, YY and ZZ can be 1D or 2D, but must have same size. If multiple turbine types
    ZZ must have the shape (n_types, shape_like_XX)
    """
    if not (0 <= random_pct <= 100):
        raise ValueError(f"random_pct must be between 0 and 100, got {random_pct}")
    x, y = np.ravel(XX), np.ravel(YY)
    # without types, the code below works with a single type
    type_lst = list(types) if types else [0]
    min_space = np.atleast_1d(min_space).astype(float)
    # feasible[i, t]: a turbine of type t may still be placed at point i
    feasible = np.ones((x.size, len(type_lst)), dtype=bool)
    if candidates is not None:
        feasible &= np.asarray(candidates, dtype=bool).ravel()[:, na]
    n_candidates = int(feasible.any(1).sum())
    smoothing = None if radius is None else _neighbourhood_mean_matrix(x, y, radius)
    if not callable(ZZ):
        z_all = np.asarray(ZZ, dtype=float).reshape(len(type_lst), x.size).T
        if smoothing is not None:
            z_all = smoothing @ z_all

    xs, ys, type_i = [], [], []
    if seed is None:
        seed = np.uint32(int((time.time() - int(time.time())) * 1e8 +
                             multiprocessing.current_process().ident + threading.get_ident()) % (2**31))
        np.random.seed(seed)
        seed = np.random.randint(0, 2**31)
    np.random.seed(seed)
    i_range = range(N_WT)
    if show_progress:
        i_range = tqdm(i_range, desc="Smartstart")
    for i in i_range:
        rows = np.flatnonzero(feasible.any(1))
        if rows.size == 0:
            raise Exception('No feasible positions for wt %d' % i)
        if not callable(ZZ):
            z = z_all[rows]
        elif random_pct == 100:
            z = np.zeros((rows.size, len(type_lst)))
        else:
            # the average over radius needs the values at all points, the plain pick only those of free points
            points = rows if smoothing is None else np.arange(x.size)
            if types:
                z = np.column_stack([ZZ(x[points], y[points], xs, ys, t, type_i) for t in type_lst])
            else:
                z = np.reshape(ZZ(x[points], y[points], xs, ys), (-1, 1))
            if smoothing is not None:
                z = (smoothing @ z)[rows]
        z = np.where(feasible[rows], z, -np.inf)

        # pick one of the <random_pct> best feasible points (and types)
        n_random = max(1, int(np.round(random_pct / 100 * np.isfinite(z).sum())))
        min_z = np.sort(z[np.isfinite(z)])[-n_random]
        choices = np.argwhere(z >= min_z)
        row, t = choices[np.random.choice(len(choices))]
        x0, y0 = x[rows[row]], y[rows[row]]
        xs.append(x0)
        ys.append(y0)
        type_i.append(t)
        if plot:
            plt.figure()
            c = plt.scatter(x[rows], y[rows], c=z.max(1))
            plt.colorbar(c)
            plt.plot(xs, ys, '2k', ms=10)
            plt.plot(xs[-1], ys[-1], '2r', ms=10)
            plt.axis('equal')
            plt.draw()
        # no turbine centre closer than the (mean of the two types') minimum spacing to the new turbine
        eff_min_space = (min_space + min_space[t]) / 2 if types else min_space
        feasible &= ((x - x0) ** 2 + (y - y0) ** 2)[:, na] >= eff_min_space[na, :] ** 2

    n_left = int(feasible.any(1).sum())
    print(f"{n_candidates} possible points, {N_WT} wt, {n_candidates / N_WT:.1f} points pr wt, "
          f"{n_left}({n_left / n_candidates * 100:.0f}%) unused points")
    if types:
        return xs, ys, type_i
    return xs, ys


def smooth_max(X, alpha, axis=0):
    '''
    Returns the smooth maximum of a matrix for positive values of alpha and smoth minimum for negative values of alpha
    Parameters
    ----------
    X : ndarray
        Matrix of which the smooth maximum is calculated.
    alpha : float
        smoothness parameter.
    axis : int, optional
        Axis along which the smooth maximum is calculated. The default is 0.

    Returns
    -------
    ndarray
        Matrix of smooth maximum values.

    '''
    return (X * np.exp(alpha * X)).sum(axis=axis) / np.exp(alpha * X).sum(axis=axis)


def smooth_max_gradient(X, alpha, axis=0):
    '''
    Parameters
    ----------
    X : ndarray
        Matrix of which the smooth maximum derivative is calculated.
    alpha : float
        smoothness parameter.
    axis : int, optional
        Axis along which the smooth maximum is calculated. The default is 0. The default is 0.

    Returns
    -------
    ndarray
        Matrix of smooth maximum derivatives.

    '''
    return np.exp(alpha * X) / np.expand_dims(np.exp(alpha * X).sum(axis=axis), axis) * \
        (1 + alpha * (X - np.expand_dims(smooth_max(X, alpha, axis=axis), axis)))


def gauss(X):
    return np.exp(-X ** 2)


def gauss_inv(X):
    return np.sqrt(-np.log(X))


def gauss_prime(X):
    return -2 * X * gauss(X)


def gauss_inv_prime(X):
    return -1 / (2 * X * gauss_inv(X))


def smooth_zero(X, alpha=1, axis=0):
    '''
    Function that from an array approximates the value cloest to zero. A differentiable alternative
    to min(abs(X)).
    Parameters
    ----------
    X : ndarray
        Matrix of which the smooth zero is calculated.
    alpha : float
        smoothness parameter.
    axis : int, optional
        Axis along which the smooth zero is calculated. The default is 0.

    Returns
    -------
    ndarray
        Matrix of smooth zero.

    '''
    sign = np.sign(X[np.expand_dims(np.argmin(np.abs(X)), axis)])
    return sign * gauss_inv(smooth_max(gauss(X), alpha, axis))


def smooth_zero_gradient(X, alpha=1, axis=0):
    '''
    Gradients of the smooth_zero function.
    Parameters
    ----------
    X : ndarray
        Matrix of which the smooth zero derivative is calculated.
    alpha : float
        smoothness parameter.
    axis : int, optional
        Axis along which the smooth zero is calculated. The default is 0.

    Returns
    -------
    ndarray
        Matrix of smooth zero derivatives.

    '''
    sign = np.sign(X[np.expand_dims(np.argmin(np.abs(X)), axis)])
    return sign * gauss_prime(X) * smooth_max_gradient(gauss(X), alpha, axis) * gauss_inv_prime(smooth_max(gauss(X), alpha, axis))


class AggregationFunction(ABC):
    def __str__(self):
        return self.__class__.__name__

    @abstractmethod
    def __call__(self, x, axis=-1):
        """compute function value over axis"""

    @abstractmethod
    def gradient(self, x, axis=-1):
        """compute gradients of aggregated value wrt x over axis"""


class StrictMax(AggregationFunction):
    """Normal max with discontinous gradient"""

    def __call__(self, x, axis=-1):
        return np.max(x, axis)

    def gradient(self, x, axis=-1):
        return x == self(np.atleast_2d(x), axis)


class StrictMin(StrictMax):
    """Normal min with discontinous gradient"""

    def __call__(self, x, axis=-1):
        return np.min(x, axis)


def SoftMax(x, alpha, axis=-1):
    """gradient of LogSumExpMax

    https://en.wikipedia.org/wiki/Softmax_function"""
    if alpha > 0:
        x_max = np.max(np.atleast_2d(x), axis)
    else:
        x_max = np.min(np.atleast_2d(x), axis)
    xn = x - np.expand_dims(x_max, axis)
    return np.exp(alpha * xn) / np.sum(np.exp(alpha * xn), axis)


class SmoothMax(AggregationFunction):
    def __init__(self, base=1):
        """
        https://en.wikipedia.org/wiki/Smooth_maximum

        Underpredict the maximum of similar values

        Parameters
        ----------
        base : float
            smoothing factor ]0;inf[. higher number gives more smooth transition
            For two numbers, (a,b), the smoothing approximately starts when |a-b| < 4*base
        """
        self.alpha = 1 / base

    def __str__(self):
        return f"{self.__class__.__name__}({1 / self.alpha})"

    def __call__(self, x, axis=-1):
        if self.alpha > 0:
            x_max = np.max(np.atleast_2d(x), axis)
        else:
            x_max = np.min(np.atleast_2d(x), axis)
        xn = x - np.expand_dims(x_max, axis)
        return np.sum(x * np.exp(self.alpha * xn), axis) / np.sum(np.exp(self.alpha * xn), axis)

    def gradient(self, x, axis=-1):
        x = np.asarray(x)
        a = self.alpha
        if a > 0:
            x_max = np.max(np.atleast_2d(x), axis)
        else:
            x_max = np.min(np.atleast_2d(x), axis)
        xn = x - np.expand_dims(x_max, axis)
        return (np.exp(a * xn) /
                np.expand_dims(np.sum(np.exp(a * xn), axis), axis) * (1 + a * (x - np.expand_dims(self(x, axis), axis))))


class SmoothMin(SmoothMax):
    def __init__(self, base=1):
        SmoothMax.__init__(self, base=-base)

    def __str__(self):
        return f"{self.__class__.__name__}({-1 / self.alpha})"


class LogSumExpMax(SmoothMax):
    """LogSumExp

    Overpredict the maximum of similar values

    Parameters
    ----------
    base : float
        smoothing factor ]0;inf[. higher number gives more smooth transition
        For two numbers, (a,b), the smoothing approximately starts when \\|a-b\\| < 4*base
    """

    def __str__(self):
        return f"{self.__class__.__name__}({1 / self.alpha})"

    def __call__(self, x, axis=-1):
        # factor used to reduce numerical errors in power
        if self.alpha > 0:
            x_max = np.max(np.atleast_2d(x), axis)
        else:
            x_max = np.min(np.atleast_2d(x), axis)
        xn = x - np.expand_dims(x_max, axis)
        alpha = self.alpha
        return x_max + 1 / alpha * np.log(np.sum(np.exp(alpha * (xn)), axis))

    def gradient(self, x, axis=-1):
        return SoftMax(x, self.alpha, axis)


class LogSumExpMin(LogSumExpMax):
    def __init__(self, base=1):
        LogSumExpMax.__init__(self, base=-base)

    def __str__(self):
        return f"{self.__class__.__name__}({-1 / self.alpha})"


def _regular_grid_shape(n_wt, ratio):
    """Number of columns and full rows of a regular grid of n_wt turbines with about ``ratio`` columns per
    row, and the number of turbines left over, which start an extra row (fewer than a full row)"""
    n_col = min(max(int(np.round((n_wt * ratio) ** 0.5)), 1), n_wt)
    n_row = n_wt // n_col
    return n_col, n_row, n_wt - n_col * n_row


def regular_generic_layout(n_wt, sx, sy, stagger, rotation, x0=0, y0=0, ratio=1.0):
    '''
    Parameters
    ----------
    n_wt : int
        number of wind turbines
    sx : float
        spacing (in turbine diameters or meters) between turbines in x direction
    sy : float
        spacing (in turbine diameters or meters) between turbines in y direction
    stagger : float
        stagger (in turbine diameters or meters) distance every other turbine column
    rotation : float
        rotational angle of the grid in degrees
    ratio : float
        ratio between number of columns and number of rows (1.0)

    Returns
    -------
    xy : array
        2D array of x- and y-coordinates (in turbine diameters or meters)

     '''

    n_col, n_row, rest = _regular_grid_shape(n_wt, ratio)
    theta = np.radians(_np2scalar(rotation))
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])
    x_grid = np.linspace(0, n_col * _np2scalar(sx), n_col, endpoint=False)
    y_grid = np.linspace(0, n_row * _np2scalar(sy), n_row, endpoint=False)
    xm, ym = np.meshgrid(x_grid, y_grid)
    ym[:, 1::2] += stagger
    x, y = xm.ravel(), ym.ravel()
    x = np.hstack((x, x_grid[:rest]))
    y = np.hstack((y, (y[-n_col: -(n_col - rest)] + _np2scalar(sy))))
    xy_grid = np.matmul(R, np.array([x, y]))
    return xy_grid + np.asarray([x0, y0])[:, na]


def regular_generic_layout_gradients(n_wt, sx, sy, stagger, rotation, x0=0, y0=0, ratio=1.0):
    '''
    Parameters
    ----------
    n_wt : int
        number of wind turbines
    sx : float
        spacing (in turbine diameters or meters) between turbines in x direction
    sy : float
        spacing (in turbine diameters or meters) between turbines in y direction
    stagger : float
        stagger (in turbine diameters or meters) distance every other turbine column
    rotation : float
        rotational angle of the grid in degrees
    ratio : float
        ratio between number of columns and number of rows (1.0)

    Returns
    -------
    dx_dsx, dy_dsx, dx_dsy, dy_dsy, dx_dr, dy_dr : tuple
        tuple of gradients of x and y with respect to x-spacing, y-spacing and grid rotation

     '''

    n_col, n_row, rest = _regular_grid_shape(n_wt, ratio)
    theta = np.radians(_np2scalar(rotation))
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])

    x_grid = np.linspace(0, n_col, n_col, endpoint=False)
    y_grid = np.zeros(n_row)
    xm, ym = np.meshgrid(x_grid, y_grid)
    x, y = xm.ravel(), ym.ravel()
    x = np.hstack((x, x_grid[:rest]))
    y = np.hstack((y, (y[-n_col:-(n_col - rest)])))
    dxy_dsx = np.matmul(R, np.array([x, y]))
    dx_dsx = dxy_dsx[0, :]
    dy_dsx = dxy_dsx[1, :]

    x_grid = np.zeros(n_col)
    y_grid = np.linspace(0, n_row, n_row, endpoint=False)
    xm, ym = np.meshgrid(x_grid, y_grid)
    x, y = xm.ravel(), ym.ravel()
    x = np.hstack((x, x_grid[:rest]))
    y = np.hstack((y, (y[-n_col:-(n_col - rest)] + 1)))
    dxy_dsy = np.matmul(R, np.array([x, y]))
    dx_dsy = dxy_dsy[0, :]
    dy_dsy = dxy_dsy[1, :]

    x_grid = np.linspace(0, n_col * _np2scalar(sx), n_col, endpoint=False)
    y_grid = np.linspace(0, n_row * _np2scalar(sy), n_row, endpoint=False)
    xm, ym = np.meshgrid(x_grid, y_grid)
    ym[:, 1::2] += stagger
    x, y = xm.ravel(), ym.ravel()
    x = np.hstack((x, x_grid[:rest]))
    y = np.hstack((y, (y[-n_col: -(n_col - rest)] + _np2scalar(sy))))
    dRdr = np.array([[-np.sin(theta), -np.cos(theta)],
                     [np.cos(theta), -np.sin(theta)]])
    dx_dr, dy_dr = np.matmul(dRdr, np.array([x, y])) * np.pi / 180

    return [dx_dsx, dy_dsx, dx_dsy, dy_dsy, dx_dr, dy_dr]


def downsample_ts(ws, wd, timestamps, start=None, end=None, freq='D'):
    if start is None:
        start = timestamps[0]
    if end is None:
        end = timestamps[-1]
    df = pd.DataFrame({'WS': ws, 'WD': wd}, index=timestamps)
    df['WD_R'] = 180 - df.WD
    df['WD_a'] = np.cos(np.radians(df.WD_R))
    df['WD_b'] = np.sin(np.radians(df.WD_R))
    bins = pd.date_range(start=start, end=end, freq=freq)
    df2 = df.groupby(pd.cut(df.index, bins=bins, labels=bins.astype(str).values[:-1]), observed=False).mean()
    df2['WD'] = 180 - np.degrees(np.arctan2(df2.WD_b, df2.WD_a))
    df2 = df2[['WS', 'WD']]
    df2.index = pd.to_datetime(df2.index)
    return df2


def fit_sectorwise_weib(ws, wd, n_sectors=12):
    sector_width = 360 / n_sectors
    bins = np.linspace(0, 360, n_sectors + 1) - sector_width / 2
    wd = np.array(wd, copy=True)
    wd[wd > 360 - sector_width / 2] = wd[wd > 360 - sector_width / 2] - 360
    df = pd.DataFrame({'WS': ws, 'WD': wd})
    df['sector'] = pd.cut(df.WD, bins=bins, labels=np.arange(n_sectors))
    As, ks, ps = [], [], []
    for sector in range(n_sectors):
        A, k = fit_weib(df.WS[df.sector == sector])
        p = df.WD[df.sector == sector].size / df.WD.size
        As.append(A)
        ks.append(k)
        ps.append(p)
    return As, ks, ps


def fit_weib(u):
    u_bar = np.mean(u)
    u3_bar = np.mean(u**3)

    def moments(p):
        A, k = p
        u_est = A * gamma(1 / k + 1)
        u3_est = A**3 * gamma(3 / k + 1)
        return (u_est - u_bar, u3_est - u3_bar)

    A, k = fsolve(moments, (u_bar, 2.0))
    return A, k


def _np2scalar(x, dtype=float):
    """
    Convert any scalar numpy value to scalar with type dtype,
    while handling regular Python values.

    Args:
        x: A value that could be either a NumPy array/scalar or a regular Python value

    Returns:
        scalar [float|int]: The dtype representation of the input value

    Raises:
        ValueError: If input is a non-scalar NumPy array
    """
    if isinstance(x, np.ndarray):
        if x.size != 1:
            raise ValueError("Input array must be scalar (size 1)")

        return dtype(x.item())

    if isinstance(x, (np.number, np.bool_)):
        return dtype(x.item())

    return dtype(x)


def plot_list_recorder(recorder, x='counter', dont_plot=None):
    keys = recorder.keys()
    dont_plot = list(dont_plot or []) + ['counter', 'plot_counter', 'iteration_coordinate', 'success', 'msg']
    do_plot = [k for k in keys if recorder[k].ndim == 1 and k not in dont_plot]
    n_plots = len(do_plot)
    rows = int(np.ceil(np.sqrt(n_plots)))
    cols = int(np.ceil(n_plots / rows))
    xs = recorder[x]

    fig = plt.figure(figsize=(10, 8))
    for i, k in enumerate(do_plot):
        try:
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.set_title(f'{k}')
            ax.plot(xs, recorder[k])
        except BaseException:
            print(f'could not plot {k}')
    plt.tight_layout()
    plt.draw()
    # plt.show()


def is_number(s):
    return isinstance(s, (numbers.Number, np.number))


def main():
    if __name__ == '__main__':
        plt.close('all')
        N_WT = 30
        min_space = 2.1

        x = np.arange(0, 20, 0.1)
        y = np.arange(0, 10, 0.1)
        YY, XX = np.meshgrid(y, x)
        val = np.sin(XX) + np.sin(YY)
        min_space = 2.1
        xs, ys = smart_start(XX, YY, val, N_WT, min_space)
        plt.figure()
        c = plt.contourf(XX, YY, val, 100)
        plt.colorbar(c)
        for i in range(N_WT):
            circle = plt.Circle((xs[i], ys[i]), min_space / 2, color='b', fill=False)
            plt.gcf().gca().add_artist(circle)
            plt.plot(xs[i], ys[i], 'rx')
        plt.axis('equal')

        plt.figure()
        xy = regular_generic_layout(n_wt=100, sx=5, sy=4, stagger=2, rotation=35, ratio=1.25, x0=20, y0=40)

        dsx = 0.1
        dxyx = regular_generic_layout(n_wt=100, sx=5 + dsx, sy=4, stagger=2, rotation=35, ratio=1.25, x0=20, y0=40)
        dxy_dsx = (dxyx - xy) / dsx
        dx_dsx, dy_dsx = dxy_dsx

        dsy = 0.1
        dxyy = regular_generic_layout(n_wt=100, sx=5, sy=4 + dsy, stagger=2, rotation=35, ratio=1.25, x0=20, y0=40)
        dxy_dsy = (dxyy - xy) / dsy
        dx_dsy, dy_dsy = dxy_dsy

        dR = 0.1
        dxyR = regular_generic_layout(n_wt=100, sx=5, sy=4, stagger=2, rotation=35 + dR, ratio=1.25, x0=20, y0=40)
        dxy_dR = (dxyR - xy) / dR
        dx_dR, dy_dR = dxy_dR

        x, y = xy
        plt.plot(x, y, '.')
        plt.axis('equal')

        dx_dsxg, dy_dsxg, dx_dsyg, dy_dsyg, dx_dRg, dy_dRg = regular_generic_layout_gradients(
            n_wt=100, sx=5, sy=4, stagger=2, rotation=35, ratio=1.25, x0=20, y0=40)
        plt.figure()
        plt.plot(dx_dsx.ravel(), dx_dsxg.ravel(), '.')
        plt.figure()
        plt.plot(dy_dsx.ravel(), dy_dsxg.ravel(), '.')
        plt.figure()
        plt.plot(dx_dsy.ravel(), dx_dsyg.ravel(), '.')
        plt.figure()
        plt.plot(dy_dsy.ravel(), dy_dsyg.ravel(), '.')

        plt.figure()
        plt.plot(dx_dR.ravel(), dx_dRg.ravel(), '.')
        plt.figure()
        plt.plot(dy_dR.ravel(), dy_dRg.ravel(), '.')
        plt.show()


main()
