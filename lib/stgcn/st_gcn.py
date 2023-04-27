"""
Skeleton stream of STSGG (thesis Sec. 3.2.1, Fig. 3.2).

ST-GCN (Yan et al., 2018) applied to the per-video skeleton sequence of the annotated
person. Instead of the global pooling + action classifier of the original model we keep
the temporal axis and return one feature vector per frame ("Temporal Skeleton Features"
in Fig. 3.1 / 3.4). To keep a one-to-one alignment between skeleton features and the
frames of the scene-graph stream, all temporal strides are 1 by default.
"""
import torch
import torch.nn as nn

from lib.stgcn.graph import Graph


class ConvTemporalGraphical(nn.Module):
    """Graph convolution: sum_k A_k X W_k  (thesis Eq. 3.1)."""

    def __init__(self, in_channels, out_channels, kernel_size, bias=True):
        super(ConvTemporalGraphical, self).__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size, kernel_size=(1, 1), bias=bias)

    def forward(self, x, A):
        assert A.size(0) == self.kernel_size
        x = self.conv(x)
        n, kc, t, v = x.size()
        x = x.view(n, self.kernel_size, kc // self.kernel_size, t, v)
        x = torch.einsum('nkctv,kvw->nctw', (x, A))
        return x.contiguous(), A


class st_gcn(nn.Module):
    """Spatial graph conv followed by a temporal conv (kernel Gamma, thesis Eq. 3.2)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dropout=0, residual=True):
        super(st_gcn, self).__init__()
        assert len(kernel_size) == 2 and kernel_size[0] % 2 == 1
        padding = ((kernel_size[0] - 1) // 2, 0)
        self.gcn = ConvTemporalGraphical(in_channels, out_channels, kernel_size[1])
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (kernel_size[0], 1), (stride, 1), padding),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        if not residual:
            self.residual = None
            self.identity = False
        elif in_channels == out_channels and stride == 1:
            self.residual = None
            self.identity = True
        else:
            self.identity = False
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        if self.identity:
            res = x
        elif self.residual is not None:
            res = self.residual(x)
        else:
            res = 0
        x, A = self.gcn(x, A)
        x = self.tcn(x) + res
        return self.relu(x), A


class SkeletonSTGCN(nn.Module):
    """
    ST-GCN backbone returning per-frame skeleton features.

    Input : (N, C, T, V, M)  - C=3 (x, y, confidence), M persons
    Output: (N, T, 256)      - joint- and person-averaged features for every frame
    """

    def __init__(self, layout='openpose', strategy='spatial', in_channels=3, temporal_kernel_size=9,
                 edge_importance_weighting=True, dropout=0.0, temporal_strides=(1, 1)):
        super(SkeletonSTGCN, self).__init__()
        self.graph = Graph(layout=layout, strategy=strategy)
        A = torch.tensor(self.graph.A, dtype=torch.float32, requires_grad=False)
        self.register_buffer('A', A)

        kernel_size = (temporal_kernel_size, A.size(0))
        s1, s2 = temporal_strides
        self.data_bn = nn.BatchNorm1d(in_channels * A.size(1))
        self.st_gcn_networks = nn.ModuleList((
            st_gcn(in_channels, 64, kernel_size, 1, residual=False),
            st_gcn(64, 64, kernel_size, 1, dropout=dropout),
            st_gcn(64, 64, kernel_size, 1, dropout=dropout),
            st_gcn(64, 64, kernel_size, 1, dropout=dropout),
            st_gcn(64, 128, kernel_size, s1, dropout=dropout),
            st_gcn(128, 128, kernel_size, 1, dropout=dropout),
            st_gcn(128, 128, kernel_size, 1, dropout=dropout),
            st_gcn(128, 256, kernel_size, s2, dropout=dropout),
            st_gcn(256, 256, kernel_size, 1, dropout=dropout),
            st_gcn(256, 256, kernel_size, 1, dropout=dropout),
        ))
        # learnable edge importance ("graph attention" in the thesis, Sec. 3.2.1)
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([nn.Parameter(torch.ones(self.A.size()))
                                                     for _ in self.st_gcn_networks])
        else:
            self.edge_importance = None
        self.out_channels = 256

    def forward(self, x):
        N, C, T, V, M = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(N * M, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)

        for i, gcn in enumerate(self.st_gcn_networks):
            A = self.A * self.edge_importance[i] if self.edge_importance is not None else self.A
            x, _ = gcn(x, A)

        _, c, t, v = x.size()
        x = x.view(N, M, c, t, v).mean(dim=4).mean(dim=1)  # (N, c, t) - pool joints and persons
        x = x.permute(0, 2, 1).contiguous()  # (N, t, c)
        if t != T:  # only when temporal strides > 1: upsample back to one feature per frame
            x = nn.functional.interpolate(x.permute(0, 2, 1), size=T, mode='linear',
                                          align_corners=False).permute(0, 2, 1).contiguous()
        return x

    def load_pretrained(self, path):
        """Load an original ST-GCN checkpoint (e.g. st_gcn.kinetics.pt). The action
        classifier ('fcn') is dropped; only weights with matching shapes are loaded."""
        state = torch.load(path, map_location='cpu')
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        own = self.state_dict()
        # original st_gcn wraps the gcn conv in the same names -> keys match directly
        loaded = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        own.update(loaded)
        self.load_state_dict(own)
        skipped = [k for k in state if k not in loaded]
        print('ST-GCN: loaded {} tensors from {} (skipped {}: {})'.format(
            len(loaded), path, len(skipped), skipped[:6]))
        return loaded
