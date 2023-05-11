"""Command line options of STSGG (defaults follow thesis Sec. 6.2)."""
from argparse import ArgumentParser


class STSGGConfig(object):

    def __init__(self, argv=None):
        self.parser = self.setup_parser()
        self.args = vars(self.parser.parse_args(argv))
        self.__dict__.update(self.args)

    @staticmethod
    def setup_parser():
        p = ArgumentParser(description='STSGG: Spatio-Temporal Scene Graph Generation')
        # ---------------------------------------------------------------- data / task
        p.add_argument('-mode', default='predcls', choices=['predcls', 'sgcls', 'sgdet'])
        p.add_argument('-data_path', default='/data/scene_understanding/action_genome/', type=str)
        p.add_argument('-datasize', default='large', choices=['large', 'mini'])
        p.add_argument('-glove_dir', default='data', help='folder with glove.6B.200d.txt')
        p.add_argument('-save_path', default='output/', type=str)
        p.add_argument('-model_path', default=None, type=str, help='checkpoint to evaluate / resume from')
        # ---------------------------------------------------------------- skeleton stream
        p.add_argument('-skeleton_layout', default='blazepose', choices=['openpose', 'alphapose', 'blazepose'])
        p.add_argument('-skeleton_path', default=None, help='pickle from tools/extract_skeletons.py '
                                                            '(default: data/skeletons_<layout>.pkl)')
        p.add_argument('-stgcn_pretrained', default=None, help='optional ST-GCN checkpoint, e.g. st_gcn.kinetics.pt '
                                                               '(openpose layout only)')
        p.add_argument('-stgcn_dropout', default=0.0, type=float)
        p.add_argument('-no_skeleton_backbone', action='store_true',
                       help='ablation: do not concatenate skeleton features to the relation representation')
        p.add_argument('-no_skeleton_tokens', action='store_true',
                       help='ablation: do not add skeleton features to the temporal decoder input')
        # ---------------------------------------------------------------- model
        p.add_argument('-enc_layer', default=1, type=int, help='spatial encoder layers')
        p.add_argument('-dec_layer', default=3, type=int, help='temporal decoder layers')
        p.add_argument('-fc_dim', default=512, type=int, help='units of the backbone FC layers')
        p.add_argument('-d_model', default=1936, type=int)
        p.add_argument('-nhead', default=8, type=int)
        p.add_argument('-dim_feedforward', default=2048, type=int)
        p.add_argument('-dropout', default=0.1, type=float)
        # ---------------------------------------------------------------- optimisation
        p.add_argument('-optimizer', default='adam', choices=['adam', 'adamw', 'sgd'])
        p.add_argument('-lr', default=1e-5, type=float)
        p.add_argument('-nepoch', default=10, type=int)
        p.add_argument('-clip', default=5.0, type=float, help='max gradient norm')
        p.add_argument('-bce_loss', action='store_true', help='BCE instead of multi-label margin loss')
        p.add_argument('-seed', default=0, type=int)
        p.add_argument('-workers', default=4, type=int)
        p.add_argument('-log_every', default=1000, type=int)
        # ---------------------------------------------------------------- evaluation
        p.add_argument('-semi_threshold', default=0.9, type=float)
        p.add_argument('-threshold_sweep', default=None, type=float, nargs='+',
                       help='extra semi-constraint thresholds to evaluate (Fig. 6.1 / 6.2), e.g. 0.7 0.75 0.8 0.85 0.9 0.95')
        p.add_argument('-results_json', default=None, help='write the recalls to this json file')
        return p

    def skeleton_file(self):
        return self.skeleton_path or 'data/skeletons_{}.pkl'.format(self.skeleton_layout)
