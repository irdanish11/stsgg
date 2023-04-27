"""
Skeleton graphs for the ST-GCN skeleton stream of STSGG (thesis Sec. 3.2.1 / 6.2).

Three skeleton topologies were used in the thesis experiments:
    - openpose  : 18 key points (OpenPose COCO-18, identical to the original ST-GCN layout)
    - alphapose : 25 key points (AlphaPose Halpe-26 with the 'head-top' point removed)
    - blazepose : 33 key points (MediaPipe BlazePose)

Adapted from st-gcn/net/utils/graph.py (Yan et al., AAAI 2018). The only functional
change is that `center` may be a list of joints (BlazePose has no neck/mid-hip joint,
so the centre of gravity is taken as the two shoulders).
"""
import numpy as np


# --------------------------------------------------------------------------- layouts
OPENPOSE_18_EDGES = [(4, 3), (3, 2), (7, 6), (6, 5), (13, 12), (12, 11), (10, 9), (9, 8),
                     (11, 5), (8, 2), (5, 1), (2, 1), (0, 1), (15, 0), (14, 0), (17, 15),
                     (16, 14)]

# Halpe-26 order: 0 nose,1 l-eye,2 r-eye,3 l-ear,4 r-ear,5 l-sho,6 r-sho,7 l-elb,8 r-elb,
# 9 l-wri,10 r-wri,11 l-hip,12 r-hip,13 l-knee,14 r-knee,15 l-ank,16 r-ank,17 head,
# 18 neck,19 mid-hip,20 l-bigtoe,21 r-bigtoe,22 l-smalltoe,23 r-smalltoe,24 l-heel,25 r-heel
# After dropping 17 (head-top) every index > 17 shifts down by one:
# 17 neck, 18 mid-hip, 19 l-bigtoe, 20 r-bigtoe, 21 l-smalltoe, 22 r-smalltoe, 23 l-heel, 24 r-heel
HALPE26_DROP = 17
ALPHAPOSE_25_EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (0, 17),
                      (5, 17), (6, 17), (5, 7), (7, 9), (6, 8), (8, 10),
                      (17, 18), (18, 11), (18, 12), (11, 13), (12, 14), (13, 15), (14, 16),
                      (15, 23), (16, 24), (19, 23), (21, 23), (20, 24), (22, 24)]

# MediaPipe POSE_CONNECTIONS + (0,9), (0,10), (0,11), (0,12) so that the face and the
# mouth are connected to the body (otherwise the graph is disconnected and the
# spatial-configuration partition is undefined).
BLAZEPOSE_33_EDGES = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
                      (9, 10), (0, 9), (0, 10), (0, 11), (0, 12),
                      (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
                      (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
                      (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
                      (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)]

LAYOUTS = {
    #  name        (num_node, edges, center)
    'openpose':  (18, OPENPOSE_18_EDGES, 1),          # neck
    'alphapose': (25, ALPHAPOSE_25_EDGES, 17),        # neck
    'blazepose': (33, BLAZEPOSE_33_EDGES, [11, 12]),  # shoulders
}


def num_joints(layout):
    return LAYOUTS[layout][0]


class Graph(object):
    """Skeleton graph with uniform / distance / spatial partitioning strategies."""

    def __init__(self, layout='openpose', strategy='spatial', max_hop=1, dilation=1):
        if layout not in LAYOUTS:
            raise ValueError('Unknown skeleton layout {}, choose from {}'.format(layout, list(LAYOUTS)))
        self.max_hop = max_hop
        self.dilation = dilation
        self.num_node, edges, center = LAYOUTS[layout]
        self.edge = [(i, i) for i in range(self.num_node)] + list(edges)
        self.center = center if isinstance(center, (list, tuple)) else [center]
        self.hop_dis = get_hop_distance(self.num_node, self.edge, max_hop=max_hop)
        assert np.isfinite(get_hop_distance(self.num_node, self.edge, max_hop=self.num_node)).all(), \
            'skeleton graph {} is not connected'.format(layout)
        self.get_adjacency(strategy)

    def get_adjacency(self, strategy):
        valid_hop = range(0, self.max_hop + 1, self.dilation)
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1
        normalize_adjacency = normalize_digraph(adjacency)

        if strategy == 'uniform':
            self.A = normalize_adjacency[None]
        elif strategy == 'distance':
            A = np.zeros((len(valid_hop), self.num_node, self.num_node))
            for i, hop in enumerate(valid_hop):
                A[i][self.hop_dis == hop] = normalize_adjacency[self.hop_dis == hop]
            self.A = A
        elif strategy == 'spatial':
            # distance of every joint to the centre of gravity (thesis Sec 3.2.1):
            # root / centripetal / centrifugal subsets
            full_hop = get_hop_distance(self.num_node, self.edge, max_hop=self.num_node)
            dist_c = full_hop[:, self.center].min(axis=1)
            A = []
            for hop in valid_hop:
                a_root = np.zeros((self.num_node, self.num_node))
                a_close = np.zeros((self.num_node, self.num_node))
                a_further = np.zeros((self.num_node, self.num_node))
                for i in range(self.num_node):
                    for j in range(self.num_node):
                        if self.hop_dis[j, i] == hop:
                            if dist_c[j] == dist_c[i]:
                                a_root[j, i] = normalize_adjacency[j, i]
                            elif dist_c[j] > dist_c[i]:
                                a_close[j, i] = normalize_adjacency[j, i]
                            else:
                                a_further[j, i] = normalize_adjacency[j, i]
                if hop == 0:
                    A.append(a_root)
                else:
                    A.append(a_root + a_close)
                    A.append(a_further)
            self.A = np.stack(A)
        else:
            raise ValueError('Unknown partition strategy {}'.format(strategy))


def get_hop_distance(num_node, edge, max_hop=1):
    A = np.zeros((num_node, num_node))
    for i, j in edge:
        A[j, i] = 1
        A[i, j] = 1
    hop_dis = np.zeros((num_node, num_node)) + np.inf
    transfer_mat = [np.linalg.matrix_power(A, d) for d in range(max_hop + 1)]
    arrive_mat = (np.stack(transfer_mat) > 0)
    for d in range(max_hop, -1, -1):
        hop_dis[arrive_mat[d]] = d
    return hop_dis


def normalize_digraph(A):
    Dl = np.sum(A, 0)
    Dn = np.zeros_like(A)
    for i in range(A.shape[0]):
        if Dl[i] > 0:
            Dn[i, i] = Dl[i] ** (-1)
    return np.dot(A, Dn)
