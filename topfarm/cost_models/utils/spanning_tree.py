import numpy as np
from scipy.sparse import coo_array, csr_array
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay, QhullError


def mst_edges(x, y):
    """Euclidean minimum spanning tree connecting the points (x, y).

    The tree is computed on the Delaunay edges, which contain it, so the cost is
    O(n log n) rather than the O(n^2) of the complete graph. Degenerate layouts
    (all points collinear, or nearly coincident points) fall back to the
    complete graph. Coincident points are connected with zero-length edges.

    Parameters
    ----------
    x, y: array_like([n_wt])
        X,Y positions of the wind turbines

    Returns
    -------
    edges: ndarray([n_wt - 1, 2], int)
        Pairs of wind turbine indices (i_wt, j_wt), with i_wt < j_wt
    lengths: ndarray([n_wt - 1])
        Length of each edge
    """
    xy = np.column_stack((np.ravel(x), np.ravel(y))).astype(float)
    n = len(xy)
    try:
        tri = Delaunay(xy) if n >= 3 else None
    except QhullError:  # all points collinear
        tri = None
    if tri is not None and len(tri.coplanar) == 0:
        # Every point is a vertex of the triangulation. Its adjacency in CSR form
        # lists each edge once per direction, and scipy's MST takes the smaller
        # of graph[i, j] and graph[j, i].
        indptr, j = tri.vertex_neighbor_vertices
        i = np.repeat(np.arange(n), np.diff(indptr))
        graph = csr_array((np.hypot(*(xy[i] - xy[j]).T), j, indptr), shape=(n, n))
    else:
        unique_xy, first, inverse = np.unique(xy, axis=0, return_index=True, return_inverse=True)
        if len(unique_xy) < n:
            # Coincident points, which qhull leaves out and scipy cannot link
            # (it reads zero weights as missing edges): connect the distinct
            # points, then attach each duplicate to its first occurrence.
            edges, lengths = mst_edges(*unique_xy.T)
            duplicate = np.flatnonzero(first[inverse] != np.arange(n))
            edges = np.vstack((first[edges], np.column_stack((first[inverse[duplicate]], duplicate))))
            edges.sort(axis=1)
            return edges, np.concatenate((lengths, np.zeros(len(duplicate))))
        # fewer than 3 points, all collinear, or nearly coincident points that
        # qhull leaves out of the triangulation
        i, j = np.triu_indices(n, 1)
        graph = coo_array((np.hypot(*(xy[i] - xy[j]).T), (i, j)), shape=(n, n))
    tree = minimum_spanning_tree(graph).tocoo()
    edges = np.column_stack((tree.row, tree.col))
    edges.sort(axis=1)
    return edges, tree.data


def mst(x, y):
    """Euclidean minimum spanning tree connecting the points (x, y).

    Returns
    -------
    connections: dict of keys (i_wt, j_wt) and value the distance between the two wind turbines

    the total cable length is simply sum(connections.values())
    """
    edges, lengths = mst_edges(x, y)
    return {(i, j): d for (i, j), d in zip(edges.tolist(), lengths.tolist())}
