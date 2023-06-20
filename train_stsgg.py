"""
Training of STSGG (thesis Sec. 6.2).

    python train_stsgg.py -mode predcls -data_path $AG -skeleton_layout blazepose \
        -skeleton_path data/skeletons_blazepose.pkl -save_path output/predcls_blazepose
"""
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataloader.action_genome import AG, cuda_collate_fn
from dataloader.skeleton import SkeletonBank
from lib.AdamW import AdamW
from lib.object_detector import detector
from lib.stsgg_common import set_seed, build_model, build_evaluator, unpack_batch, RelationLoss, recalls, dump_json
from lib.stsgg_config import STSGGConfig

np.set_printoptions(precision=3)


def main():
    conf = STSGGConfig()
    set_seed(conf.seed)
    if not os.path.exists(conf.save_path):
        os.makedirs(conf.save_path)
    for k in sorted(conf.args):
        print(k, ':', conf.args[k])

    filter_small = conf.mode != 'predcls'
    ds_train = AG(mode='train', datasize=conf.datasize, data_path=conf.data_path,
                  filter_nonperson_box_frame=True, filter_small_box=filter_small)
    dl_train = torch.utils.data.DataLoader(ds_train, shuffle=True, num_workers=conf.workers,
                                           collate_fn=cuda_collate_fn, pin_memory=False)
    ds_test = AG(mode='test', datasize=conf.datasize, data_path=conf.data_path,
                 filter_nonperson_box_frame=True, filter_small_box=filter_small)
    dl_test = torch.utils.data.DataLoader(ds_test, shuffle=False, num_workers=conf.workers,
                                          collate_fn=cuda_collate_fn, pin_memory=False)

    skeletons = SkeletonBank(conf.skeleton_file(), layout=conf.skeleton_layout)
    device = torch.device('cuda:0')

    # frozen Faster R-CNN (incl. RPN), trained on Action Genome
    object_detector = detector(train=True, object_classes=ds_train.object_classes, use_SUPPLY=True,
                               mode=conf.mode).to(device=device)
    object_detector.eval()

    model = build_model(conf, ds_train, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('STSGG trainable parameters: {:.2f}M'.format(n_params / 1e6))

    start_epoch = 0
    if conf.model_path:
        ckpt = torch.load(conf.model_path, map_location=device)
        model.load_state_dict(ckpt['state_dict'])
        start_epoch = ckpt.get('epoch', -1) + 1
        print('resumed from', conf.model_path)

    evaluator = build_evaluator(conf, ds_train, constraint='with')
    criterion = RelationLoss(conf.mode, len(ds_train.spatial_relationships),
                             len(ds_train.contacting_relationships), bce=conf.bce_loss)

    if conf.optimizer == 'adamw':
        optimizer = AdamW(model.parameters(), lr=conf.lr)
    elif conf.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=conf.lr)
    else:
        optimizer = optim.SGD(model.parameters(), lr=conf.lr, momentum=0.9, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, 'max', patience=1, factor=0.5, threshold=1e-4,
                                  threshold_mode='abs', min_lr=1e-7)

    history = []
    for epoch in range(start_epoch, conf.nepoch):
        # ------------------------------------------------------------------ train
        model.train()
        object_detector.is_train = True
        tr = []
        start = time.time()
        for b, data in enumerate(dl_train):
            im_data, im_info, gt_boxes, num_boxes, index = unpack_batch(data, device)
            gt_annotation = ds_train.gt_annotations[index]
            skeleton = skeletons.sequence(ds_train.video_list[index], device=device)

            with torch.no_grad():  # no gradients into Faster R-CNN
                entry = object_detector(im_data, im_info, gt_boxes, num_boxes, gt_annotation, im_all=None)
            pred = model(entry, skeleton)

            losses = criterion(pred)
            loss = sum(losses.values())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=conf.clip, norm_type=2)
            optimizer.step()
            tr.append(pd.Series({k: v.item() for k, v in losses.items()}))

            if b % conf.log_every == 0 and b >= conf.log_every:
                tpb = (time.time() - start) / conf.log_every
                print('\ne{:2d}  b{:5d}/{:5d}  {:.3f}s/batch, {:.1f}m/epoch'.format(
                    epoch, b, len(dl_train), tpb, len(dl_train) * tpb / 60))
                print(pd.concat(tr[-conf.log_every:], axis=1).mean(1), flush=True)
                start = time.time()

        ckpt_path = os.path.join(conf.save_path, 'model_{}.tar'.format(epoch))
        torch.save({'state_dict': model.state_dict(), 'epoch': epoch, 'conf': conf.args}, ckpt_path)
        print('*' * 40)
        print('saved', ckpt_path)
        if skeletons.missing:
            print('warning: {} frames had no entry in the skeleton file'.format(skeletons.missing))

        # ------------------------------------------------------------------ validate (with constraint)
        model.eval()
        object_detector.is_train = False
        with torch.no_grad():
            for data in dl_test:
                im_data, im_info, gt_boxes, num_boxes, index = unpack_batch(data, device)
                gt_annotation = ds_test.gt_annotations[index]
                skeleton = skeletons.sequence(ds_test.video_list[index], device=device)
                entry = object_detector(im_data, im_info, gt_boxes, num_boxes, gt_annotation, im_all=None)
                pred = model(entry, skeleton)
                evaluator.evaluate_scene_graph(gt_annotation, pred)
        evaluator.print_stats()
        r = recalls(evaluator)
        history.append({'epoch': epoch, 'with_constraint': r})
        dump_json(os.path.join(conf.save_path, 'val_history.json'), history)
        scheduler.step(r[20] / 100.0)
        evaluator.reset_result()


if __name__ == '__main__':
    main()
