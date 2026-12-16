import topfarm
import openmdao.api as om
from topfarm.cost_models.utils.spanning_tree import mst_edges
from topfarm.cost_models.cost_model_wrappers import CostModelComponent
from topfarm.plotting import XYPlotComp
from IPython.display import display

import numpy as np
import matplotlib.pylab as plt


class ElNetComp(om.ExplicitComponent):
    def initialize(self):
        self.options.declare('n_wt', types=int)

    def setup(self):
        self.add_input(topfarm.x_key, np.zeros(self.options['n_wt']))  # units='m'
        self.add_input(topfarm.y_key, np.zeros(self.options['n_wt']))  # units='m'


class ElNetLength(ElNetComp):
    def setup(self):
        super().setup()
        self.add_output('elnet_length', 0.0)  # units='m'

        # The partials are exact, but the length is not smooth: its gradient
        # jumps wherever moving the turbines changes the tree topology
        self.declare_partials('elnet_length', [topfarm.x_key, topfarm.y_key])

    def compute(self, inputs, outputs):
        _, lengths = mst_edges(inputs[topfarm.x_key], inputs[topfarm.y_key])
        outputs['elnet_length'] = lengths.sum()

    def compute_partials(self, inputs, J):
        x, y = inputs[topfarm.x_key], inputs[topfarm.y_key]
        edges, lengths = mst_edges(x, y)
        i, j = edges.T
        # The length's gradient with respect to a turbine's position is the sum
        # of the unit vectors from its neighbours in the tree to it. Zero-length
        # edges (coincident turbines) have x[i] - x[j] = 0, so dividing them by
        # 1 instead keeps them out of the gradient.
        lengths = np.where(lengths > 0, lengths, 1.0)
        ux, uy = (x[i] - x[j]) / lengths, (y[i] - y[j]) / lengths
        n_wt = len(x)
        J['elnet_length', topfarm.x_key] = np.bincount(i, ux, n_wt) - np.bincount(j, ux, n_wt)
        J['elnet_length', topfarm.y_key] = np.bincount(i, uy, n_wt) - np.bincount(j, uy, n_wt)


class PlotElNet(ElNetComp):
    def compute(self, inputs, outputs):
        x, y = inputs[topfarm.x_key], inputs[topfarm.y_key]
        edges, lengths = mst_edges(x, y)
        plt.plot(x[edges.T], y[edges.T], color='r')
        plt.plot(x, y, 'o')
        plt.axis('equal')
        plt.title(f'Total Length = {lengths.sum()}')


class ElNetCost(CostModelComponent):
    def __init__(self, n_wt, length_key='elnet_length', **kwargs):
        self.n_wt = n_wt
        self.length_key = length_key
        CostModelComponent.__init__(self, [(self.length_key, 0.0)], self.n_wt,
                                    self.cost, self.grad, objective=False,  # input_units=['m'],
                                    **kwargs)

    def initialize(self):
        self.options.declare('cost_per_meter')

    def cost(self, **kwargs):
        return self.options['cost_per_meter'] * kwargs[self.length_key]

    def grad(self, **kwargs):
        return [self.options['cost_per_meter']]


class XYElPlotComp(XYPlotComp):
    """Plotting component for turbine locations"""

    def plot_current_position(self, x, y):
        edges, _ = mst_edges(x, y)
        self.ax.plot(x[edges.T], y[edges.T], color='r')
        for c, x_, y_ in zip(self.colors, x, y):
            self.ax.plot(x_, y_, 'o', color=c, ms=5)
            self.ax.plot(x_, y_, 'xk', ms=4)
        self.ax.plot([], [], 'xk', label='Current position')


class XYCablePlotComp(XYPlotComp):
    def __init__(self, memory=10, delay=0.001, plot_initial=True, plot_improvements_only=False, ax=None, legendloc=1):
        if ax is None:
            self.fig, ax = plt.subplots(1, 1)
        else:
            self.fig = plt.gcf()
        self.hdisplay = display("", display_id=True)
        XYPlotComp.__init__(self, ax=ax)

    def plot_current_position(self, x, y):
        edges, _ = mst_edges(x, y)
        self.ax.plot(x[edges.T], y[edges.T], color='r')
        XYPlotComp.plot_current_position(self, x, y)

    def compute(self, inputs, outputs):
        XYPlotComp.compute(self, inputs, outputs)
        if self.hdisplay:  # in the test environment, this is None
            self.hdisplay.update(self.fig)
