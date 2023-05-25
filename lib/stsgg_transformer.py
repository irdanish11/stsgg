"""
Head of STSGG: Spatio-Temporal Transformer (STTran) with the proposed modification of the
temporal-decoder input (thesis Sec. 3.2.4, Fig. 3.5, Eq. 3.7 - 3.11).

    Z_i   = [X_i, ..., X_{i+eta-1}]                 spatially contextualised relations (Eq. 3.7)
    K     = [k_i, ..., k_{i+eta-1}]                 temporal skeleton features         (Eq. 3.9)
    Psi_i = < Z_i , K >                              concatenated along the sequence axis (Eq. 3.8)
    Q = K = Psi_i + E_f ,  V = Psi_i                 E_f: frame encodings               (Eq. 3.10)
    Psi^  = Att_dec(Q, K, V)                                                            (Eq. 3.11)

The skeleton tokens only act as extra keys/values; their outputs are discarded and the
relation outputs are read back exactly as in STTran ('latter' mode: the relations of a
frame are taken from the window in which that frame is the latter one, frame 0 from the
first window).

Encoder/decoder layers are the original STTran layers (lib/transformer.py).
"""
import torch
import torch.nn as nn

from lib.transformer import TransformerEncoderLayer, TransformerDecoderLayer, TransformerEncoder, TransformerDecoder

# torch>=1.2 wants boolean key_padding_masks (torch 2.x refuses uint8); torch 1.1 has no bool.
MASK_DTYPE = torch.bool if hasattr(torch, 'bool') else torch.uint8


class SkeletonAwareTransformer(nn.Module):

    def __init__(self, enc_layer_num=1, dec_layer_num=3, embed_dim=1936, nhead=8, dim_feedforward=2048,
                 dropout=0.1, window_size=2, mode='latter', use_skeleton_tokens=True):
        super(SkeletonAwareTransformer, self).__init__()
        assert window_size == 2, 'STTran / STSGG use a sliding window of size 2 (thesis Sec. 6.2)'
        assert mode in ('latter', 'both')
        self.mode = mode
        self.window_size = window_size
        self.use_skeleton_tokens = use_skeleton_tokens

        encoder_layer = TransformerEncoderLayer(embed_dim=embed_dim, nhead=nhead,
                                                dim_feedforward=dim_feedforward, dropout=dropout)
        self.local_attention = TransformerEncoder(encoder_layer, enc_layer_num)

        decoder_layer = TransformerDecoderLayer(embed_dim=embed_dim, nhead=nhead,
                                                dim_feedforward=dim_feedforward, dropout=dropout)
        self.global_attention = TransformerDecoder(decoder_layer, dec_layer_num, embed_dim)

        # frame encodings E_f (present and next frame in the window)
        self.position_embedding = nn.Embedding(window_size, embed_dim)
        nn.init.uniform_(self.position_embedding.weight)

    def forward(self, features, im_idx, skeleton_tokens=None):
        """
        :param features:        (R, D) relation representations from the two-stream backbone
        :param im_idx:          (R,)   frame index of every relation (sorted, float)
        :param skeleton_tokens: (T, D) skeleton feature of every frame of the video (T >= b)
        """
        D = features.shape[1]
        device = features.device
        im_idx_long = im_idx.long()
        b = int(im_idx_long[-1].item() + 1)
        counts = torch.bincount(im_idx_long, minlength=b)
        l = int(counts.max().item())

        # ------------------------------------------------------------------ spatial encoder
        rel_input = torch.zeros([l, b, D], device=device)
        masks = torch.ones([b, l], dtype=MASK_DTYPE, device=device)
        for i in range(b):
            n = int(counts[i].item())
            rel_input[:n, i, :] = features[im_idx_long == i]
            masks[i, :n] = 0
        local_output, local_attention_weights = self.local_attention(rel_input, masks)
        local_output = local_output.permute(1, 0, 2).contiguous().view(-1, D)[masks.view(-1) == 0]

        if b == 1:  # a single frame has no temporal context
            return local_output, None, local_attention_weights

        # ------------------------------------------------------------------ temporal decoder
        use_skel = self.use_skeleton_tokens and skeleton_tokens is not None
        n_skel = self.window_size if use_skel else 0
        seq_len = l * 2 + n_skel
        n_win = b - 1

        global_input = torch.zeros([seq_len, n_win, D], device=device)
        position_embed = torch.zeros([seq_len, n_win, D], device=device)
        global_masks = torch.ones([n_win, seq_len], dtype=MASK_DTYPE, device=device)
        idx = -torch.ones([seq_len, n_win], device=device)

        for j in range(n_win):
            sel = (im_idx_long == j) | (im_idx_long == j + 1)
            n0 = int(counts[j].item())
            n1 = int(counts[j + 1].item())
            n = n0 + n1
            # Z_j: relations of frame j followed by the relations of frame j+1
            global_input[:n, j, :] = local_output[sel]
            idx[:n, j] = im_idx[sel]
            position_embed[:n0, j, :] = self.position_embedding.weight[0]
            position_embed[n0:n, j, :] = self.position_embedding.weight[1]
            global_masks[j, :n] = 0
            if use_skel:
                # K_j: skeleton features of frame j and j+1 appended along the sequence axis
                global_input[n:n + 2, j, :] = skeleton_tokens[j:j + 2]
                position_embed[n:n + 2, j, :] = self.position_embedding.weight
                global_masks[j, n:n + 2] = 0  # idx stays -1 -> outputs are discarded

        global_output, global_attention_weights = self.global_attention(global_input, global_masks, position_embed)

        output = torch.zeros_like(features)
        if self.mode == 'both':
            for j in range(n_win):
                if j == 0:
                    output[im_idx_long == j] = global_output[:, j][idx[:, j] == j]
                if j == n_win - 1:
                    output[im_idx_long == j + 1] = global_output[:, j][idx[:, j] == j + 1]
                else:
                    output[im_idx_long == j + 1] = (global_output[:, j][idx[:, j] == j + 1] +
                                                    global_output[:, j + 1][idx[:, j + 1] == j + 1]) / 2
        else:  # latter
            for j in range(n_win):
                if j == 0:
                    output[im_idx_long == j] = global_output[:, j][idx[:, j] == j]
                output[im_idx_long == j + 1] = global_output[:, j][idx[:, j] == j + 1]

        return output, global_attention_weights, local_attention_weights
