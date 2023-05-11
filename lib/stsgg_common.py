"""Shared helpers for train_stsgg.py / test_stsgg.py."""
import copy
import json
import random

import numpy as np
import torch
import torch.nn as nn

from lib.evaluation_recall import BasicSceneGraphEvaluator
from lib.stsgg import STSGG


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(conf, dataset, device):
    model = STSGG(mode=conf.mode,
                  attention_class_num=len(dataset.attention_relationships),
                  spatial_class_num=len(dataset.spatial_relationships),
                  contact_class_num=len(dataset.contacting_relationships),
                  obj_classes=dataset.object_classes,
                  enc_layer_num=conf.enc_layer,
                  dec_layer_num=conf.dec_layer,
                  skeleton_layout=conf.skeleton_layout,
                  fc_dim=conf.fc_dim,
                  d_model=conf.d_model,
                  nhead=conf.nhead,
                  dim_feedforward=conf.dim_feedforward,
                  dropout=conf.dropout,
                  stgcn_pretrained=conf.stgcn_pretrained,
                  stgcn_dropout=conf.stgcn_dropout,
                  glove_dir=conf.glove_dir,
                  use_skeleton_backbone=not conf.no_skeleton_backbone,
                  use_skeleton_tokens=not conf.no_skeleton_tokens)
    return model.to(device)


def build_evaluator(conf, dataset, constraint, semithreshold=None):
    return BasicSceneGraphEvaluator(mode=conf.mode,
                                    AG_object_classes=dataset.object_classes,
                                    AG_all_predicates=dataset.relationship_classes,
                                    AG_attention_predicates=dataset.attention_relationships,
                                    AG_spatial_predicates=dataset.spatial_relationships,
                                    AG_contacting_predicates=dataset.contacting_relationships,
                                    iou_threshold=0.5,
                                    constraint=constraint,
                                    semithreshold=semithreshold)


def unpack_batch(data, device):
    im_data = copy.deepcopy(data[0].to(device))
    im_info = copy.deepcopy(data[1].to(device))
    gt_boxes = copy.deepcopy(data[2].to(device))
    num_boxes = copy.deepcopy(data[3].to(device))
    return im_data, im_info, gt_boxes, num_boxes, data[4]


class RelationLoss(object):
    """L_total = L_p + L_o (thesis Eq. 5.4, 5.5): cross entropy for attention relations,
    multi-label margin loss for spatial / contacting relations, cross entropy for objects."""

    def __init__(self, mode, n_spatial, n_contact, bce=False):
        self.mode = mode
        self.n_spatial = n_spatial
        self.n_contact = n_contact
        self.bce = bce
        self.ce_loss = nn.CrossEntropyLoss()
        self.mlm_loss = nn.MultiLabelMarginLoss()
        self.bce_loss = nn.BCELoss()

    def __call__(self, pred):
        dev = pred['attention_distribution'].device
        attention_label = torch.tensor(pred['attention_gt'], dtype=torch.long).to(dev).squeeze()
        if attention_label.dim() == 0:
            attention_label = attention_label.view(1)
        n = len(pred['spatial_gt'])
        if self.bce:
            spatial_label = torch.zeros([n, self.n_spatial], dtype=torch.float32, device=dev)
            contact_label = torch.zeros([n, self.n_contact], dtype=torch.float32, device=dev)
            for i in range(n):
                spatial_label[i, pred['spatial_gt'][i]] = 1
                contact_label[i, pred['contacting_gt'][i]] = 1
        else:
            spatial_label = -torch.ones([n, self.n_spatial], dtype=torch.long, device=dev)
            contact_label = -torch.ones([n, self.n_contact], dtype=torch.long, device=dev)
            for i in range(n):
                spatial_label[i, :len(pred['spatial_gt'][i])] = torch.tensor(pred['spatial_gt'][i])
                contact_label[i, :len(pred['contacting_gt'][i])] = torch.tensor(pred['contacting_gt'][i])

        losses = {}
        if self.mode in ('sgcls', 'sgdet'):
            losses['object_loss'] = self.ce_loss(pred['distribution'], pred['labels'])
        losses['attention_relation_loss'] = self.ce_loss(pred['attention_distribution'], attention_label)
        if self.bce:
            losses['spatial_relation_loss'] = self.bce_loss(pred['spatial_distribution'], spatial_label)
            losses['contact_relation_loss'] = self.bce_loss(pred['contacting_distribution'], contact_label)
        else:
            losses['spatial_relation_loss'] = self.mlm_loss(pred['spatial_distribution'], spatial_label)
            losses['contact_relation_loss'] = self.mlm_loss(pred['contacting_distribution'], contact_label)
        return losses


def recalls(evaluator):
    return {int(k): float(np.mean(v)) * 100.0 for k, v in evaluator.result_dict[evaluator.mode + '_recall'].items()}


def dump_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    print('results written to', path)
