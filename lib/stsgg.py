"""
STSGG: Spatio-Temporal Scene Graph Generation with a two-stream (skeleton + object detection)
backbone and a modified STTran head.  Reconstruction of the model described in Chapter 3 of
the thesis (Fig. 3.1, 3.4, 3.5).

Two-stream backbone (Fig. 3.4)
    skeleton stream : skeleton sequence -> ST-GCN -> temporal skeleton features -> FC (512)
    object stream   : Faster R-CNN (frozen, lib/object_detector.py)
                        subject RoI feature (2048) -> FC (512)                 W_s  (Eq. 3.3)
                        object  RoI feature (2048) -> FC (512)                 W_o
                        union-box RoIAlign (+) box masks f_box -> FC (512)     W_u
                        predicted labels -> semantic embeddings s_i, s_j (2 x 200, GloVe)
    concat [skel, subj, obj, union, s_i, s_j] -> FC -> relation representation (d_model = 1936)

Head (Fig. 3.5)
    spatial encoder (1 layer) -> temporal decoder (3 layers) whose input is the window of
    relation representations concatenated with the skeleton features of the window
    (Eq. 3.8) -> linear classifiers for attention / spatial / contacting relations.
"""
import torch
import torch.nn as nn

from lib.word_vectors import obj_edge_vectors
from lib.sttran import ObjectClassifier
from lib.stsgg_transformer import SkeletonAwareTransformer
from lib.stgcn import SkeletonSTGCN


class SkeletonStream(nn.Module):
    """ST-GCN + FC (thesis Fig. 3.2). Returns per-frame features (T, fc_dim) and the raw
    temporal skeleton features (T, 256)."""

    def __init__(self, layout, fc_dim=512, strategy='spatial', dropout=0.0, pretrained=None):
        super(SkeletonStream, self).__init__()
        self.stgcn = SkeletonSTGCN(layout=layout, strategy=strategy, dropout=dropout)
        if pretrained:
            self.stgcn.load_pretrained(pretrained)
        self.fc = nn.Sequential(nn.Linear(self.stgcn.out_channels, fc_dim), nn.ReLU(inplace=True))

    def forward(self, skeleton):
        """skeleton: (C, T, V, M) or (1, C, T, V, M)"""
        if skeleton.dim() == 4:
            skeleton = skeleton.unsqueeze(0)
        temporal = self.stgcn(skeleton)[0]  # (T, 256)
        return self.fc(temporal), temporal


class STSGG(nn.Module):

    def __init__(self, mode='sgdet', attention_class_num=None, spatial_class_num=None, contact_class_num=None,
                 obj_classes=None, enc_layer_num=1, dec_layer_num=3, skeleton_layout='openpose',
                 fc_dim=512, d_model=1936, nhead=8, dim_feedforward=2048, dropout=0.1,
                 stgcn_pretrained=None, stgcn_dropout=0.0, glove_dir='data',
                 use_skeleton_backbone=True, use_skeleton_tokens=True):
        super(STSGG, self).__init__()
        assert mode in ('sgdet', 'sgcls', 'predcls')
        self.mode = mode
        self.obj_classes = obj_classes
        self.use_skeleton_backbone = use_skeleton_backbone
        self.use_skeleton_tokens = use_skeleton_tokens
        self.use_skeleton = use_skeleton_backbone or use_skeleton_tokens

        # ----------------------------------------------------------- object detection stream
        self.object_classifier = ObjectClassifier(mode=self.mode, obj_classes=self.obj_classes)

        # union-box features u_ij (256x7x7) (+) f_box(b_i, b_j)   (Eq. 3.3)
        self.union_func1 = nn.Conv2d(1024, 256, 1, 1)
        self.conv = nn.Sequential(
            nn.Conv2d(2, 256 // 2, kernel_size=7, stride=2, padding=3, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256 // 2, momentum=0.01),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(256 // 2, 256, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256, momentum=0.01),
        )
        # all FC layers of the backbone have the same number of units (Sec. 3.2.4)
        self.subj_fc = nn.Linear(2048, fc_dim)
        self.obj_fc = nn.Linear(2048, fc_dim)
        self.vr_fc = nn.Linear(256 * 7 * 7, fc_dim)

        embed_vecs = obj_edge_vectors(obj_classes, wv_type='glove.6B', wv_dir=glove_dir, wv_dim=200)
        self.obj_embed = nn.Embedding(len(obj_classes), 200)
        self.obj_embed.weight.data = embed_vecs.clone()
        self.obj_embed2 = nn.Embedding(len(obj_classes), 200)
        self.obj_embed2.weight.data = embed_vecs.clone()

        # ----------------------------------------------------------- skeleton stream
        if self.use_skeleton:
            self.skeleton_stream = SkeletonStream(skeleton_layout, fc_dim=fc_dim, dropout=stgcn_dropout,
                                                  pretrained=stgcn_pretrained)

        # ----------------------------------------------------------- fusion FC -> relation repr.
        fused_dim = 3 * fc_dim + 2 * 200 + (fc_dim if use_skeleton_backbone else 0)
        self.fusion_fc = nn.Sequential(nn.Linear(fused_dim, d_model), nn.ReLU(inplace=True))

        # temporal skeleton features -> tokens for the temporal decoder (Eq. 3.8, 3.9)
        if use_skeleton_tokens:
            self.skel_token_proj = nn.Linear(self.skeleton_stream.stgcn.out_channels, d_model)

        # ----------------------------------------------------------- head
        self.glocal_transformer = SkeletonAwareTransformer(enc_layer_num=enc_layer_num, dec_layer_num=dec_layer_num,
                                                           embed_dim=d_model, nhead=nhead,
                                                           dim_feedforward=dim_feedforward, dropout=dropout,
                                                           mode='latter', use_skeleton_tokens=use_skeleton_tokens)

        self.a_rel_compress = nn.Linear(d_model, attention_class_num)
        self.s_rel_compress = nn.Linear(d_model, spatial_class_num)
        self.c_rel_compress = nn.Linear(d_model, contact_class_num)

    def forward(self, entry, skeleton=None):
        """
        :param entry:    output of the (frozen) Faster R-CNN detector, see lib/object_detector.py
        :param skeleton: (C, T, V, M) skeleton sequence of the T frames of the video
        """
        entry = self.object_classifier(entry)
        im_idx = entry['im_idx']
        frame_of_rel = im_idx.long()

        # ---- object detection stream
        subj_rep = self.subj_fc(entry['features'][entry['pair_idx'][:, 0]])
        obj_rep = self.obj_fc(entry['features'][entry['pair_idx'][:, 1]])
        vr = self.union_func1(entry['union_feat']) + self.conv(entry['spatial_masks'])
        vr = self.vr_fc(vr.view(-1, 256 * 7 * 7))

        subj_class = entry['pred_labels'][entry['pair_idx'][:, 0]]
        obj_class = entry['pred_labels'][entry['pair_idx'][:, 1]]
        subj_emb = self.obj_embed(subj_class)
        obj_emb = self.obj_embed2(obj_class)

        parts = [subj_rep, obj_rep, vr, subj_emb, obj_emb]

        # ---- skeleton stream
        skel_tokens = None
        if self.use_skeleton:
            assert skeleton is not None, 'STSGG needs the skeleton sequence of the video'
            skel_fc, skel_temporal = self.skeleton_stream(skeleton)  # (T, fc), (T, 256)
            n_frames_needed = int(frame_of_rel.max().item()) + 1
            assert skel_fc.shape[0] >= n_frames_needed, \
                'skeleton sequence has {} frames, relations refer to {}'.format(skel_fc.shape[0], n_frames_needed)
            if self.use_skeleton_backbone:
                parts = [skel_fc[frame_of_rel]] + parts
            if self.use_skeleton_tokens:
                skel_tokens = self.skel_token_proj(skel_temporal)

        rel_features = self.fusion_fc(torch.cat(parts, dim=1))

        # ---- spatio-temporal transformer head
        global_output, _, _ = self.glocal_transformer(features=rel_features, im_idx=im_idx,
                                                      skeleton_tokens=skel_tokens)

        entry['attention_distribution'] = self.a_rel_compress(global_output)
        entry['spatial_distribution'] = torch.sigmoid(self.s_rel_compress(global_output))
        entry['contacting_distribution'] = torch.sigmoid(self.c_rel_compress(global_output))
        return entry
