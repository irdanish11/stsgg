"""
Skeleton extraction for Action Genome (skeleton stream input of STSGG).

Produces  <out>  (pickle, see dataloader/skeleton.py) with one skeleton per annotated frame.
The person to use is the one annotated by Action Genome (annotations/person_bbox.pkl): for
multi-person estimators the skeleton with the highest IoU with that box is kept, for
BlazePose (single person) the image is cropped around that box first.

Backends
--------
blazepose  (33 joints)  runs MediaPipe Pose directly:
    pip install mediapipe opencv-python
    python tools/extract_skeletons.py -backend blazepose -data_path $AG -out data/skeletons_blazepose.pkl -workers 8

openpose   (18 joints)  reads JSON written by the OpenPose demo with the COCO model, one
                        folder per video:
    for v in $AG/frames/*; do
      ./build/examples/openpose/openpose.bin --model_pose COCO --image_dir $v \
          --write_json $OP_JSON/$(basename $v) --display 0 --render_pose 0
    done
    python tools/extract_skeletons.py -backend openpose -data_path $AG -json_dir $OP_JSON -out data/skeletons_openpose.pkl

alphapose  (25 joints)  reads AlphaPose results with the Halpe-26 model (head-top dropped),
                        one folder per video:
    for v in $AG/frames/*; do
      python scripts/demo_inference.py --cfg configs/halpe_26/resnet/256x192_res50_lr1e-3_1x.yaml \
          --checkpoint pretrained_models/halpe26_fast_res50_256x192.pth --indir $v --outdir $AP_JSON/$(basename $v)
    done
    python tools/extract_skeletons.py -backend alphapose -data_path $AG -json_dir $AP_JSON -out data/skeletons_alphapose.pkl
"""
import argparse
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.stgcn.graph import HALPE26_DROP, num_joints  # noqa: E402

LAYOUT_OF_BACKEND = {'openpose': 'openpose', 'alphapose': 'alphapose', 'blazepose': 'blazepose'}


# ----------------------------------------------------------------------------- helpers
def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def kp_box(kp):
    valid = kp[:, 2] > 0
    if not valid.any():
        return None
    xy = kp[valid, :2]
    return [xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()]


def pick_person(candidates, person_box):
    """candidates: list of (V, 3) arrays in pixels. Pick the best match to the AG person box."""
    if not candidates:
        return None
    if person_box is None:
        return max(candidates, key=lambda k: k[:, 2].sum())
    best, best_score = None, -1.0
    for kp in candidates:
        box = kp_box(kp)
        score = iou(box, person_box) if box is not None else 0.0
        # tie-break by the number of joints that fall inside the person box
        inside = ((kp[:, 0] >= person_box[0]) & (kp[:, 0] <= person_box[2]) &
                  (kp[:, 1] >= person_box[1]) & (kp[:, 1] <= person_box[3]) & (kp[:, 2] > 0)).mean()
        score = score + 1e-3 * inside
        if score > best_score:
            best, best_score = kp, score
    return best


def normalise(kp, w, h):
    out = kp.astype(np.float32).copy()
    out[:, 0] /= float(w)
    out[:, 1] /= float(h)
    out[out[:, 2] <= 0] = 0
    return out


def load_person_boxes(data_path):
    with open(os.path.join(data_path, 'annotations', 'person_bbox.pkl'), 'rb') as f:
        person_bbox = pickle.load(f)
    videos = {}
    for name in sorted(person_bbox.keys()):
        video, _ = name.split('/')
        videos.setdefault(video, []).append(name)
    return person_bbox, videos


def first_box(entry):
    boxes = entry['bbox']
    if boxes is None or len(boxes) == 0:
        return None
    return [float(v) for v in boxes[0]]


# ----------------------------------------------------------------------------- openpose / alphapose
def read_openpose(json_dir, frame_name):
    video, frame = frame_name.split('/')
    stem = os.path.splitext(frame)[0]
    path = os.path.join(json_dir, video, stem + '_keypoints.json')
    if not os.path.exists(path):
        return []
    with open(path) as f:
        people = json.load(f).get('people', [])
    out = []
    for p in people:
        kp = np.array(p['pose_keypoints_2d'], dtype=np.float32).reshape(-1, 3)
        if kp.shape[0] != 18:
            raise ValueError('{}: expected 18 OpenPose (COCO) joints, got {}. Run OpenPose with --model_pose COCO'
                             .format(path, kp.shape[0]))
        out.append(kp)
    return out


_alphapose_cache = {}


def read_alphapose(json_dir, frame_name):
    video, frame = frame_name.split('/')
    if video not in _alphapose_cache:
        path = os.path.join(json_dir, video, 'alphapose-results.json')
        per_image = {}
        if os.path.exists(path):
            with open(path) as f:
                for det in json.load(f):
                    kp = np.array(det['keypoints'], dtype=np.float32).reshape(-1, 3)
                    if kp.shape[0] != 26:
                        raise ValueError('{}: expected Halpe-26 keypoints, got {}'.format(path, kp.shape[0]))
                    kp = np.delete(kp, HALPE26_DROP, axis=0)  # -> 25 joints
                    per_image.setdefault(os.path.basename(det['image_id']), []).append(kp)
        _alphapose_cache.clear()  # keep one video in memory
        _alphapose_cache[video] = per_image
    return _alphapose_cache[video].get(frame, [])


def run_json_backend(args, person_bbox, videos):
    reader = read_openpose if args.backend == 'openpose' else read_alphapose
    V = num_joints(LAYOUT_OF_BACKEND[args.backend])
    frames, found = {}, 0
    for vi, (video, names) in enumerate(sorted(videos.items())):
        for name in names:
            entry = person_bbox[name]
            w, h = entry['bbox_size']
            kp = pick_person(reader(args.json_dir, name), first_box(entry))
            if kp is None:
                frames[name] = np.zeros((V, 3), dtype=np.float32)
            else:
                frames[name] = normalise(kp, w, h)
                found += 1
        if vi % 500 == 0:
            print('{}/{} videos, skeletons found in {}/{} frames'.format(vi, len(videos), found, len(frames)))
    return frames, found


# ----------------------------------------------------------------------------- blazepose (mediapipe)
_pose = None


def _init_mediapipe(model_complexity):
    global _pose
    import mediapipe as mp
    _pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=model_complexity,
                                   enable_segmentation=False, min_detection_confidence=0.3)


def _blazepose_video(job):
    import cv2
    frames_path, names, boxes, margin = job
    out = {}
    for name, box in zip(names, boxes):
        img = cv2.imread(os.path.join(frames_path, name))
        if img is None:
            out[name] = np.zeros((33, 3), dtype=np.float32)
            continue
        h, w = img.shape[:2]
        if box is not None:
            bw, bh = box[2] - box[0], box[3] - box[1]
            x1 = int(max(0, box[0] - margin * bw)); y1 = int(max(0, box[1] - margin * bh))
            x2 = int(min(w, box[2] + margin * bw)); y2 = int(min(h, box[3] + margin * bh))
            if x2 - x1 < 8 or y2 - y1 < 8:
                x1, y1, x2, y2 = 0, 0, w, h
        else:
            x1, y1, x2, y2 = 0, 0, w, h
        crop = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        res = _pose.process(crop)
        kp = np.zeros((33, 3), dtype=np.float32)
        if res.pose_landmarks is not None:
            cw, ch = x2 - x1, y2 - y1
            for j, lm in enumerate(res.pose_landmarks.landmark):
                kp[j] = [(x1 + lm.x * cw) / w, (y1 + lm.y * ch) / h, lm.visibility]
            kp[:, 0:2] = np.clip(kp[:, 0:2], 0, 1)
        out[name] = kp
    return out


def run_blazepose(args, person_bbox, videos):
    frames_path = os.path.join(args.data_path, 'frames')
    jobs = [(frames_path, names, [first_box(person_bbox[n]) for n in names], args.margin)
            for _, names in sorted(videos.items())]
    frames, found = {}, 0
    with Pool(args.workers, initializer=_init_mediapipe, initargs=(args.model_complexity,)) as pool:
        for vi, res in enumerate(pool.imap_unordered(_blazepose_video, jobs, chunksize=4)):
            frames.update(res)
            found += sum(int(k[:, 2].sum() > 0) for k in res.values())
            if vi % 200 == 0:
                print('{}/{} videos, skeletons found in {}/{} frames'.format(vi, len(jobs), found, len(frames)),
                      flush=True)
    return frames, found


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-backend', required=True, choices=['openpose', 'alphapose', 'blazepose'])
    parser.add_argument('-data_path', required=True, help='Action Genome root (annotations/, frames/)')
    parser.add_argument('-out', required=True, help='output pickle')
    parser.add_argument('-json_dir', default=None, help='OpenPose / AlphaPose output root (one folder per video)')
    parser.add_argument('-workers', type=int, default=4, help='processes for blazepose')
    parser.add_argument('-model_complexity', type=int, default=2, help='mediapipe pose model (0,1,2)')
    parser.add_argument('-margin', type=float, default=0.2, help='relative margin around the AG person box')
    parser.add_argument('-max_videos', type=int, default=None, help='debug: only process the first N videos')
    args = parser.parse_args()

    person_bbox, videos = load_person_boxes(args.data_path)
    if args.max_videos:
        videos = dict(sorted(videos.items())[:args.max_videos])
    print('{} videos, {} frames'.format(len(videos), sum(len(v) for v in videos.values())))

    if args.backend == 'blazepose':
        frames, found = run_blazepose(args, person_bbox, videos)
    else:
        if not args.json_dir:
            parser.error('-json_dir is required for {}'.format(args.backend))
        frames, found = run_json_backend(args, person_bbox, videos)

    layout = LAYOUT_OF_BACKEND[args.backend]
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with open(args.out, 'wb') as f:
        pickle.dump({'layout': layout, 'num_joints': num_joints(layout), 'frames': frames}, f, protocol=4)
    print('saved {} ({} frames, skeleton found in {:.1f}%)'.format(
        args.out, len(frames), 100.0 * found / max(1, len(frames))))


if __name__ == '__main__':
    main()
