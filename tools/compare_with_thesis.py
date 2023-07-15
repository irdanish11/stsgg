"""
Compare evaluation results (json files written by test_stsgg.py -results_json) with the numbers
reported in the thesis (Tables 6.1, 6.2, 6.3).

    python tools/compare_with_thesis.py results/*.json
"""
import json
import sys

# THESIS[constraint][layout][mode] = (R@10, R@20, R@50)
THESIS = {
    'with': {
        'openpose':  {'predcls': (71.3, 73.1, 73.1), 'sgcls': (50.2, 51.8, 51.8), 'sgdet': (27.6, 35.9, 39.8)},
        'alphapose': {'predcls': (72.9, 75.4, 75.4), 'sgcls': (50.9, 53.4, 53.4), 'sgdet': (28.3, 36.8, 41.3)},
        'blazepose': {'predcls': (73.2, 75.8, 75.8), 'sgcls': (51.4, 53.7, 53.7), 'sgdet': (28.7, 37.1, 41.6)},
        'sttran':    {'predcls': (68.6, 71.8, 71.8), 'sgcls': (46.4, 47.5, 47.5), 'sgdet': (25.2, 34.1, 37.0)},
    },
    'no': {
        'openpose':  {'predcls': (80.4, 96.3, 97.3), 'sgcls': (57.1, 65.6, 69.1), 'sgdet': (26.0, 37.7, 51.9)},
        'alphapose': {'predcls': (81.9, 97.1, 98.1), 'sgcls': (57.8, 66.4, 70.4), 'sgdet': (26.9, 39.5, 53.1)},
        'blazepose': {'predcls': (82.6, 97.6, 98.8), 'sgcls': (58.3, 66.9, 71.1), 'sgdet': (27.5, 40.0, 53.7)},
        'sttran':    {'predcls': (77.9, 94.2, 99.1), 'sgcls': (54.0, 63.7, 66.4), 'sgdet': (24.6, 36.2, 48.8)},
    },
    'semi': {
        'openpose':  {'predcls': (75.3, 86.5, 87.1), 'sgcls': (52.8, 58.9, 59.1), 'sgdet': (25.1, 37.3, 45.1)},
        'alphapose': {'predcls': (75.9, 87.2, 88.6), 'sgcls': (53.4, 59.7, 61.5), 'sgdet': (25.6, 38.7, 46.3)},
        'blazepose': {'predcls': (76.5, 87.7, 89.2), 'sgcls': (53.8, 60.1, 62.1), 'sgdet': (26.2, 39.1, 46.9)},
        'sttran':    {'predcls': (73.2, 83.1, 84.0), 'sgcls': (51.2, 56.5, 56.8), 'sgdet': (24.6, 35.9, 44.0)},
    },
}


def main(paths):
    print('{:<10} {:<7} {:<6} {:>5}  {:>8} {:>8} {:>7}   {:>8}'.format(
        'layout', 'mode', 'constr', 'K', 'result', 'thesis', 'diff', 'STTran'))
    for path in paths:
        with open(path) as f:
            res = json.load(f)
        layout, mode = res['skeleton_layout'], res['mode']
        for constr in ('with', 'semi', 'no'):
            got = res['recall'].get(constr)
            if got is None:
                continue
            ref = THESIS[constr][layout][mode]
            base = THESIS[constr]['sttran'][mode]
            for i, k in enumerate((10, 20, 50)):
                r = got[str(k)] if str(k) in got else got[k]
                print('{:<10} {:<7} {:<6} R@{:<3} {:8.1f} {:8.1f} {:+7.1f}   {:8.1f}'.format(
                    layout, mode, constr, k, r, ref[i], r - ref[i], base[i]))


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
