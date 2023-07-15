# STSGG: Spatio-Temporal Scene Graph Generation

**Spatio-Temporal Scene Graph Generation using Multi-Level ST-GCN & Transformers**

This repository contains the code for my MS (Data Science) thesis at the National University of Computer & Emerging Sciences (FAST-NU), Islamabad, supervised by Dr. Faisal Cheema.

STSGG builds a **scene graph for every frame of a video**: it finds the objects, then predicts how the person relates to each one over time. Relations come in three kinds: attention (`looking_at`), spatial (`in_front_of`) and contact (`holding`). Most scene graph models work on a single image and ignore how people move. STSGG adds a **human-skeleton stream** based on ST-GCN next to the usual object-detection stream. It feeds the motion of the body into both the relation features and the temporal reasoning of the transformer.

---

## Why spatio-temporal scene graphs?

A scene graph `G = (O, E)` describes a scene as objects (nodes) and the relations between them (edges), such as *person — holding — cup*. Scene graphs help image retrieval, captioning, visual question answering and action recognition. Videos are harder than images:

- **Relations change over time.** *Lifting* and *putting down* a box can look the same in a single frame.
- **Relations depend on each other in time.** *Paying money* is often followed by *buying coffee*.
- **Motion separates similar predicates.** For example, *walk* and *run*.

Earlier dynamic scene graph models, such as STTran and MV-SGGEN, look at object appearance across frames. They do not use the graph structure of the person performing the action. STSGG adds that structure through a spatio-temporal graph convolution network over human skeletons.

---

## Architecture

![STSGG architecture](docs/images/stsgg_architecture.png)

STSGG has a **two-stream backbone** and a **modified Spatio-Temporal Transformer (STTran) head**.

```mermaid
flowchart LR
    V[Video frames] --> SK[Skeleton extractor<br/>OpenPose / AlphaPose / BlazePose]
    V --> FR[Faster R-CNN<br/>ResNet-101]
    SK --> ST[ST-GCN] --> K[Temporal skeleton<br/>features κ]
    FR --> OBJ[Subject / object features,<br/>union-box RoIAlign, labels]
    K --> FUSE[Concat + FC<br/>relation representations]
    OBJ --> FUSE
    FUSE --> ENC[Spatial encoder]
    ENC --> CAT["Concat ⟨Z, K⟩"]
    K --> CAT
    CAT --> DEC[Temporal decoder] --> CLS[Attention / spatial /<br/>contact classifiers]
    CLS --> G[Spatio-temporal<br/>scene graph]
```

### 1. Two-stream backbone

![Two-stream backbone](docs/images/two_stream_backbone.png)

**Skeleton stream (ST-GCN).** A pose estimator extracts the person's skeleton in every frame. Each sequence becomes a graph `G = (X, A)` with `X ∈ ℝ^(T×C×V)`, where joints are the nodes. Edges connect bones within a frame and the same joint across consecutive frames. ST-GCN applies spatial graph convolutions, using spatial-configuration partitioning into root, centripetal and centrifugal groups, followed by temporal convolutions. The output is one **temporal skeleton feature** per frame. Three skeleton topologies are supported:

| Pose estimator | Key points |
|---|---|
| OpenPose | 18 |
| AlphaPose | 25 |
| BlazePose | 33 |

**Object-detection stream (Faster R-CNN).** A Faster R-CNN detector with a ResNet-101 backbone and a region proposal network runs on every frame. It is trained on Action Genome and frozen while STSGG trains. For each detected subject–object pair it provides:

- subject and object visual features (2048-d each),
- a union-box feature map from RoIAlign, combined with masks generated from the two bounding boxes,
- predicted class labels, used as 200-d GloVe semantic embeddings.

**Fusion.** The skeleton features, subject features, object features and union-box features each pass through their own FC layer of equal width. These are concatenated with the label embeddings, and a final FC layer produces the **relation representation** of each pair.

### 2. Transformer head (modified STTran)

![Transformer head](docs/images/transformer_head.png)

- **Spatial encoder.** Self-attention over all relation representations within a frame captures the spatial context.
- **Temporal decoder.** A sliding window of `η` frames, `Zᵢ = [Xᵢ, …, Xᵢ₊η₋₁]`, passes messages between neighbouring frames, with learned frame encodings added.
- **Proposed modification.** The temporal skeleton features of the same window, `K = [κᵢ, …, κᵢ₊η₋₁]`, are concatenated with the encoder output along the temporal axis. This gives a new decoder input:

  ```
  Ψᵢ = ⟨Zᵢ, K⟩,    Q = K = Ψᵢ + E_f,    V = Ψᵢ
  ```

  As a result, the decoder can attend to how the person's pose changes while it reasons about how relations evolve.
- **Classifiers.** Linear heads predict attention, spatial and contact relations for each subject–object pair. Joined across frames, the predicted triplets form the spatio-temporal scene graph.

**Loss.** A multi-label margin loss over predicates (one pair can have several true relations, such as *holding* and *touching*) plus a cross-entropy object loss: `L_total = L_p + L_o`.

---

## Dataset and evaluation

**Action Genome** is built on Charades. It has about 265K annotated frames, 583K bounding boxes for 35 object classes plus *person*, and 1.7M instances of 25 relation classes (3 attention, 6 spatial, 16 contact).

**Tasks**
- **PredCLS:** ground-truth boxes and labels are given; predict the predicates.
- **SGCLS:** ground-truth boxes are given; predict the object labels and the predicates.
- **SGDET:** detect the objects (IoU ≥ 0.5) and predict the predicates.

**Graph generation strategies:** *With Constraint* (at most one predicate per pair), *No Constraint* (multiple predicates per pair) and *Semi Constraint* (all predicates with confidence above a threshold, 0.9 by default). The metric is Recall@K for K ∈ {10, 20, 50}.

**Training setup:**
- Optimizer: Adam, learning rate 1e-5, batch size 1 video, gradient clipping at 5.
- Detector NMS: per-class, IoU threshold 0.4.
- Transformer: window η = 2 with stride 1; 1 encoder layer and 3 decoder layers; 8 attention heads; d_model = 1936; FFN size 2048; dropout 0.1.

---

## Results

These are the Action Genome results reported in the thesis (Tables 6.1–6.3). On every task and every graph generation strategy, all three skeleton variants beat image-based and dynamic baselines, with one exception: PredCLS R@50 under No Constraint. All methods use the same object detector. **BlazePose**, with the richest skeleton at 33 key points, gives the best results. A richer skeleton consistently helps: OpenPose < AlphaPose < BlazePose.

Gains of STSGG (BlazePose) over STTran at **R@20**:

| Strategy | PredCLS | SGCLS | SGDET |
|---|---|---|---|
| With Constraint | +4.0 | +6.2 | +3.0 |
| Semi Constraint | +4.6 | +3.6 | +3.2 |
| No Constraint | +3.4 | +3.2 | +3.8 |

<details open>
<summary><b>With Constraint</b></summary>

| Method | PredCLS R@10 | R@20 | R@50 | SGCLS R@10 | R@20 | R@50 | SGDET R@10 | R@20 | R@50 |
|---|---|---|---|---|---|---|---|---|---|
| VRD | 55.5 | 64.9 | 65.2 | 36.2 | 39.7 | 40.1 | 19.0 | 27.1 | 32.4 |
| MSDN | 65.5 | 68.5 | 68.5 | 43.9 | 45.1 | 45.1 | 24.1 | 32.4 | 34.5 |
| VCTree | 66.0 | 69.3 | 69.3 | 44.1 | 45.3 | 45.3 | 24.4 | 32.6 | 34.7 |
| RelDN | 66.3 | 69.5 | 69.5 | 44.3 | 45.4 | 45.4 | 24.5 | 32.8 | 34.9 |
| GPS-Net | 66.8 | 69.9 | 69.9 | 45.3 | 46.5 | 46.5 | 24.7 | 33.1 | 35.1 |
| STTran | 68.6 | 71.8 | 71.8 | 46.4 | 47.5 | 47.5 | 25.2 | 34.1 | 37.0 |
| STSGG (OpenPose) | 71.3 | 73.1 | 73.1 | 50.2 | 51.8 | 51.8 | 27.6 | 35.9 | 39.8 |
| STSGG (AlphaPose) | 72.9 | 75.4 | 75.4 | 50.9 | 53.4 | 53.4 | 28.3 | 36.8 | 41.3 |
| **STSGG (BlazePose)** | **73.2** | **75.8** | **75.8** | **51.4** | **53.7** | **53.7** | **28.7** | **37.1** | **41.6** |

</details>

<details>
<summary><b>Semi Constraint</b> (threshold 0.9)</summary>

| Method | PredCLS R@10 | R@20 | R@50 | SGCLS R@10 | R@20 | R@50 | SGDET R@10 | R@20 | R@50 |
|---|---|---|---|---|---|---|---|---|---|
| VRD | 55.5 | 64.9 | 65.2 | 36.2 | 39.7 | 40.1 | 19.0 | 27.1 | 32.4 |
| MSDN | 69.6 | 78.9 | 79.9 | 48.3 | 54.1 | 54.5 | 23.2 | 34.2 | 41.5 |
| VCTree | 70.1 | 78.2 | 79.6 | 49.0 | 53.7 | 54.0 | 23.7 | 34.8 | 40.4 |
| RelDN | 70.7 | 78.8 | 80.3 | 49.4 | 53.9 | 54.1 | 24.1 | 35.0 | 40.7 |
| GPS-Net | 71.3 | 81.2 | 82.0 | 50.2 | 55.0 | 55.2 | 24.5 | 35.3 | 41.9 |
| STTran | 73.2 | 83.1 | 84.0 | 51.2 | 56.5 | 56.8 | 24.6 | 35.9 | 44.0 |
| STSGG (OpenPose) | 75.3 | 86.5 | 87.1 | 52.8 | 58.9 | 59.1 | 25.1 | 37.3 | 45.1 |
| STSGG (AlphaPose) | 75.9 | 87.2 | 88.6 | 53.4 | 59.7 | 61.5 | 25.6 | 38.7 | 46.3 |
| **STSGG (BlazePose)** | **76.5** | **87.7** | **89.2** | **53.8** | **60.1** | **62.1** | **26.2** | **39.1** | **46.9** |

</details>

<details>
<summary><b>No Constraint</b></summary>

| Method | PredCLS R@10 | R@20 | R@50 | SGCLS R@10 | R@20 | R@50 | SGDET R@10 | R@20 | R@50 |
|---|---|---|---|---|---|---|---|---|---|
| VRD | 59.6 | 78.5 | 99.2 | 39.2 | 49.8 | 52.6 | 19.1 | 28.8 | 40.5 |
| MSDN | 74.9 | 92.7 | 99.0 | 51.2 | 61.8 | 65.0 | 23.1 | 34.7 | 46.5 |
| VCTree | 75.5 | 92.9 | 99.3 | 52.4 | 62.0 | 65.1 | 23.9 | 35.3 | 46.8 |
| RelDN | 75.7 | 93.0 | 99.0 | 52.9 | 62.4 | 65.1 | 24.1 | 35.4 | 46.8 |
| GPS-Net | 76.0 | 93.6 | **99.5** | 53.6 | 63.3 | 66.0 | 24.4 | 35.7 | 47.3 |
| STTran | 77.9 | 94.2 | 99.1 | 54.0 | 63.7 | 66.4 | 24.6 | 36.2 | 48.8 |
| STSGG (OpenPose) | 80.4 | 96.3 | 97.3 | 57.1 | 65.6 | 69.1 | 26.0 | 37.7 | 51.9 |
| STSGG (AlphaPose) | 81.9 | 97.1 | 98.1 | 57.8 | 66.4 | 70.4 | 26.9 | 39.5 | 53.1 |
| **STSGG (BlazePose)** | **82.6** | **97.6** | 98.8 | **58.3** | **66.9** | **71.1** | **27.5** | **40.0** | **53.7** |

</details>

**Robustness to the semi-constraint threshold.** STSGG stays ahead of all baselines at every threshold from 0.7 to 0.95:

| SGDET R@20 | SGCLS R@20 |
|---|---|
| ![SGDET R@20 vs threshold](docs/images/sgdet_r20_threshold.png) | ![SGCLS R@20 vs threshold](docs/images/sgcls_r20_threshold.png) |

---

## Repository layout

```
├── train.py / test.py              # STTran baseline: training / evaluation
├── train_stsgg.py / test_stsgg.py  # STSGG: training / evaluation (all three strategies, threshold sweep)
├── lib/
│   ├── stsgg.py                    # STSGG model: two-stream backbone + fusion + head
│   ├── stsgg_transformer.py        # STTran head with the skeleton-augmented temporal decoder
│   ├── stsgg_config.py             # command-line options
│   ├── stsgg_common.py             # loss and evaluation helpers
│   ├── stgcn/                      # ST-GCN skeleton stream and graphs (OpenPose/AlphaPose/BlazePose)
│   ├── sttran.py, transformer.py   # STTran baseline
│   ├── object_detector.py          # Faster R-CNN wrapper
│   └── evaluation_recall.py        # Recall@K evaluator
├── dataloader/
│   ├── action_genome.py            # Action Genome frames + annotations
│   └── skeleton.py                 # per-video skeleton sequences
├── tools/
│   ├── extract_skeletons.py        # BlazePose / OpenPose / AlphaPose → skeleton pickle
│   └── compare_with_thesis.py      # print evaluation results next to the thesis tables
├── fasterRCNN/                     # Faster R-CNN detector
├── st-gcn/                         # upstream ST-GCN (git submodule)
└── docs/images/                    # thesis figures
```

---

## Getting started

### 1. Environment

Python 3.8, PyTorch 1.10.2 and CUDA 11.3. PyTorch 1.10 is the newest release that can build the Faster R-CNN CUDA extension.

```bash
git clone --recursive https://github.com/irdanish11/stsgg.git && cd stsgg

conda create -n stsgg python=3.8 -y && conda activate stsgg
pip install torch==1.10.2+cu113 torchvision==0.11.3+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html
pip install -r requirements_stsgg.txt

# compiled extensions
cd lib/draw_rectangles && python setup.py build_ext --inplace && cd ../..
cd lib/fpn/box_intersections_cpu && python setup.py build_ext --inplace && cd ../../..
cd fasterRCNN/lib && python setup.py build develop && cd ../..
```

BlazePose skeleton extraction uses MediaPipe, which needs Python 3.9 or newer, so it runs in a separate environment set up from `requirements_blazepose.txt`.

### 2. Data

- **Action Genome**, processed with the official toolkit, in `$AG/annotations` and `$AG/frames`.
- `dataloader/object_bbox_and_relationship_filtersmall.pkl` (from the STTran repository), needed for SGCLS and SGDET.
- **Faster R-CNN trained on Action Genome**, saved as `fasterRCNN/models/faster_rcnn_ag.pth` (from the STTran repository).
- **GloVe** `glove.6B.200d.txt` in `data/` (or pass `-glove_dir`).
- Optional: ST-GCN Kinetics weights `st_gcn.kinetics.pt`, for the `openpose` layout only.

### 3. Skeletons

```bash
# BlazePose, 33 joints (runs MediaPipe itself)
python tools/extract_skeletons.py -backend blazepose -data_path $AG -out data/skeletons_blazepose.pkl -workers 8

# OpenPose, 18 joints / AlphaPose, 25 joints: run the pose estimator first (see the script's docstring)
python tools/extract_skeletons.py -backend openpose  -data_path $AG -json_dir $OP_JSON -out data/skeletons_openpose.pkl
python tools/extract_skeletons.py -backend alphapose -data_path $AG -json_dir $AP_JSON -out data/skeletons_alphapose.pkl
```

### 4. Train and evaluate

```bash
for MODE in predcls sgcls sgdet; do
  python train_stsgg.py -mode $MODE -data_path $AG -skeleton_layout blazepose \
      -skeleton_path data/skeletons_blazepose.pkl -save_path output/${MODE}_blazepose
  python test_stsgg.py  -mode $MODE -data_path $AG -skeleton_layout blazepose \
      -skeleton_path data/skeletons_blazepose.pkl -model_path output/${MODE}_blazepose/model_9.tar \
      -threshold_sweep 0.7 0.75 0.8 0.85 0.9 0.95 -results_json results/${MODE}_blazepose.json
done
python tools/compare_with_thesis.py results/*.json
```

**Ablations:**
- `-no_skeleton_tokens` keeps the skeleton features in the backbone only.
- `-no_skeleton_backbone` keeps them in the temporal decoder only.
- Both flags together give STTran with an extra fusion FC layer.

The STTran baseline is trained and evaluated with `train.py` and `test.py`.

---

## Future work

- Scale to larger and more complex video datasets, such as VidOR.
- Add more context, such as global scene context and longer temporal context.
- Add other modalities, such as text and audio.
- Reduce the compute and memory cost of long frame sequences.

## Acknowledgements

This work builds on:
- **STTran:** Cong et al., *Spatial-Temporal Transformer for Dynamic Scene Graph Generation*, ICCV 2021. This repository is based on its code base (MIT license).
- **ST-GCN:** Yan et al., *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition*, AAAI 2018.
- **Faster R-CNN:** Ren et al., NeurIPS 2015, using the [faster-rcnn.pytorch](https://github.com/jwyang/faster-rcnn.pytorch) implementation.
- **Action Genome:** Ji et al., CVPR 2020.

## Citation

```bibtex
@mastersthesis{danish2023stsgg,
  author  = {Irfan Danish},
  title   = {Spatio-Temporal Scene Graph Generation},
  school  = {National University of Computer and Emerging Sciences},
  address = {Islamabad, Pakistan},
  year    = {2023}
}
```

## License

MIT. See [`LICENSE`](LICENSE).
