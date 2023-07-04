"""
Evaluation of STSGG with the three graph generation strategies (thesis Sec. 5.3, 6.1, Tables 6.1-6.3)
and, optionally, the semi-constraint threshold sweep (Fig. 6.1 / 6.2).

    python test_stsgg.py -mode sgcls -data_path $AG -skeleton_layout blazepose \
        -skeleton_path data/skeletons_blazepose.pkl -model_path output/sgcls_blazepose/model_9.tar \
        -threshold_sweep 0.7 0.75 0.8 0.85 0.9 0.95 -results_json results/sgcls_blazepose.json
"""
import torch

from dataloader.action_genome import AG, cuda_collate_fn
from dataloader.skeleton import SkeletonBank
from lib.object_detector import detector
from lib.stsgg_common import build_model, build_evaluator, unpack_batch, recalls, dump_json
from lib.stsgg_config import STSGGConfig


def main():
    conf = STSGGConfig()
    for k in sorted(conf.args):
        print(k, ':', conf.args[k])
    assert conf.model_path, '-model_path is required'

    ds = AG(mode='test', datasize=conf.datasize, data_path=conf.data_path,
            filter_nonperson_box_frame=True, filter_small_box=conf.mode != 'predcls')
    dl = torch.utils.data.DataLoader(ds, shuffle=False, num_workers=0, collate_fn=cuda_collate_fn)
    skeletons = SkeletonBank(conf.skeleton_file(), layout=conf.skeleton_layout)

    device = torch.device('cuda:0')
    object_detector = detector(train=False, object_classes=ds.object_classes, use_SUPPLY=True,
                               mode=conf.mode).to(device=device)
    object_detector.eval()

    model = build_model(conf, ds, device)
    model.eval()
    ckpt = torch.load(conf.model_path, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    print('*' * 50)
    print('CKPT {} is loaded'.format(conf.model_path))

    evaluators = {
        'with': build_evaluator(conf, ds, 'with'),
        'semi': build_evaluator(conf, ds, 'semi', semithreshold=conf.semi_threshold),
        'no': build_evaluator(conf, ds, 'no'),
    }
    for th in conf.threshold_sweep or []:
        evaluators['semi@{:.2f}'.format(th)] = build_evaluator(conf, ds, 'semi', semithreshold=th)

    with torch.no_grad():
        for b, data in enumerate(dl):
            im_data, im_info, gt_boxes, num_boxes, index = unpack_batch(data, device)
            gt_annotation = ds.gt_annotations[index]
            skeleton = skeletons.sequence(ds.video_list[index], device=device)
            entry = object_detector(im_data, im_info, gt_boxes, num_boxes, gt_annotation, im_all=None)
            pred = model(entry, skeleton)
            for ev in evaluators.values():
                ev.evaluate_scene_graph(gt_annotation, dict(pred))
            if b % 200 == 0:
                print('{}/{}'.format(b, len(dl)), flush=True)

    results = {'mode': conf.mode, 'skeleton_layout': conf.skeleton_layout, 'model_path': conf.model_path,
               'semi_threshold': conf.semi_threshold, 'recall': {}}
    for name, ev in evaluators.items():
        print('------------------------- {} constraint -------------------------'.format(name))
        ev.print_stats()
        results['recall'][name] = recalls(ev)
    if conf.results_json:
        dump_json(conf.results_json, results)


if __name__ == '__main__':
    main()
