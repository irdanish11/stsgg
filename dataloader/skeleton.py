"""
Skeleton sequences for the Action Genome frames.

The skeleton file is produced by tools/extract_skeletons.py and is a pickle:
    {
      'layout': 'openpose' | 'alphapose' | 'blazepose',
      'num_joints': V,
      'frames': { '<video>.mp4/<frame>.png': np.float32 array (V, 3) [x/W, y/H, confidence] }
    }
x and y are normalised to [0, 1] by the frame width / height. Missing detections are zeros.
"""
import pickle

import numpy as np
import torch


class SkeletonBank(object):

    def __init__(self, path, layout=None):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.layout = data['layout']
        self.num_joints = int(data['num_joints'])
        self.frames = data['frames']
        if layout is not None and layout != self.layout:
            raise ValueError('skeleton file {} has layout {}, but -skeleton_layout is {}'.format(
                path, self.layout, layout))
        self.missing = 0
        print('SkeletonBank: {} frames with {} skeletons ({} joints) from {}'.format(
            len(self.frames), self.layout, self.num_joints, path))

    def sequence(self, frame_names, device=None, conf_threshold=0.0):
        """
        Builds the ST-GCN input of one video.
        :param frame_names: list of AG frame names in temporal order (AG.video_list[index])
        :return: tensor (C=3, T, V, M=1)
        """
        T, V = len(frame_names), self.num_joints
        seq = np.zeros((T, V, 3), dtype=np.float32)
        for t, name in enumerate(frame_names):
            kp = self.frames.get(name)
            if kp is None:
                self.missing += 1
                continue
            seq[t] = kp
        # ST-GCN normalisation (as in st-gcn/feeder): centre the coordinates, zero-out
        # joints that were not detected
        seq[:, :, 0:2] -= 0.5
        invalid = seq[:, :, 2] <= conf_threshold
        seq[invalid] = 0
        x = torch.from_numpy(seq).permute(2, 0, 1).contiguous().unsqueeze(-1)  # (3, T, V, 1)
        if device is not None:
            x = x.to(device)
        return x
