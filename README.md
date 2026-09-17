# Canvas-VLN

Anonymous code release for **Canvas-VLN**, a continuous vision-and-language navigation
(VLN-CE) model built on Qwen3-VL-8B-Instruct.

Canvas-VLN predicts one of three outputs at every decision:

- an ordered pixel trajectory on the current 35-degree downward trajectory canvas;
- **TURN_LEFT n** or **TURN_RIGHT n**, where each turn unit is 15 degrees;
- **STOP**.

The model receives a horizontal RGB observation for semantic context, a trajectory
canvas for pixel-space motion prediction, and Gated Execution-Trajectory Memory
(GETM). GETM draws the robot's executed path on historical anchor images and links
local coordinate frames with concise natural-language turn transitions.

This is an evaluation-only release. It contains the inference/controller code and
frozen R2R-CE and RxR-CE English validation configurations needed to reproduce the
reported metrics from a separately released Hugging Face checkpoint.

## Repository layout

~~~text
.
├── configs/
│   ├── camera.yaml
│   ├── eval_r2r_val_unseen.yaml
│   ├── eval_rxr_en_val_unseen.yaml
│   └── subsets/rxr_val_unseen_geodesic_invalid.json
├── scripts/
│   ├── evaluate.sh
│   ├── evaluate_val_unseen.sh
│   ├── prepare_rxr.sh
│   ├── recompute_eval_metrics.py
│   └── runtime_env.sh
├── src/canvas_vln/       # policy, controller, Habitat rollout, and metrics
├── requirements.txt
├── LICENSE
└── README.md
~~~

## Frozen dependencies

The reported evaluation was run with the following core stack:

| Component | Version |
|---|---:|
| Python | 3.9.25 |
| PyTorch | 2.7.1 + CUDA 12.8 |
| Transformers | 4.57.0 |
| Habitat-Lab | 0.2.4 |
| Habitat-Sim | 0.2.4 |
| NumPy | 1.26.4 |
| InternNav | commit 7a5c62400ac45b313d9b709c740b64191556a242 |

Habitat-Sim is sensitive to the Python, CUDA, and NumPy ABI. Install a working
Habitat-Lab/Habitat-Sim 0.2.4 environment first, then install the remaining
dependencies. Keep NumPy on the 1.26 series.

## Installation

Clone this repository and the frozen InternNav scaffold:

~~~bash
curl -L https://anonymous.4open.science/api/repo/Canvas-VLN-C3A6/zip \
  -o Canvas-VLN.zip
unzip Canvas-VLN.zip
cd Canvas-VLN

mkdir -p baselines
git clone https://github.com/InternRobotics/InternNav.git baselines/InternNav
git -C baselines/InternNav checkout 7a5c62400ac45b313d9b709c740b64191556a242
~~~

Create and activate the Conda environment:

~~~bash
conda create -n canvasvln python=3.9.25 -y
conda activate canvasvln

python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install numpy==1.26.4
~~~

Install Habitat-Lab and Habitat-Sim 0.2.4 following their official installation
instructions. Evaluation also requires a FlashAttention-2 build compatible with the
installed Python, PyTorch, CUDA, and C++ ABI. Install it after PyTorch:

~~~bash
python -m pip install flash-attn --no-build-isolation
~~~

## Data

Matterport3D assets and VLN-CE annotations are not redistributed with this
repository. Obtain each resource from its official source:

- Matterport3D (MP3D) scene assets: [Chang et al., 2017, official dataset
  page](https://niessner.github.io/Matterport/). Access requires accepting the
  Matterport3D terms of use.
- [R2R-CE v1-3](https://github.com/jacobkrantz/VLN-CE#episodes-room-to-room-r2r)
- [RxR-CE v0 guide data](https://github.com/jacobkrantz/VLN-CE)

Arrange the files as follows:

~~~text
data/raw/
├── mp3d/
│   └── <scene_id>/<scene_id>.glb
├── r2r_ce/
│   └── val_unseen/
│       ├── val_unseen.json.gz
│       └── val_unseen_gt.json.gz
└── rxr/
    └── val_unseen/
        ├── val_unseen_guide.json.gz
        └── val_unseen_guide_gt.json.gz
~~~

Generate the deterministic English-only RxR guide file:

~~~bash
bash scripts/prepare_rxr.sh data/raw/rxr
~~~

This creates **val_unseen_guide_en.json.gz** while keeping both en-US and en-IN
instructions. The expected evaluation sizes are:

| Dataset | Split | Episodes |
|---|---|---:|
| R2R-CE | val_unseen | 1,839 |
| RxR-CE English | val_unseen, full conservative set | 3,669 |
| RxR-CE English | val_unseen, reachable-only primary set | 3,570 |

## Checkpoint

Download the separately released Hugging Face checkpoint into the path used by the
frozen evaluation configs:

~~~bash
hf download <HF_MODEL_ID> --local-dir checkpoints/canvas-vln
~~~

Before publishing this anonymous repository, replace **<HF_MODEL_ID>** with the
anonymous Hugging Face model identifier. The directory must contain both the model
weights and the saved Qwen3-VL processor/tokenizer files.

## Reproduce validation metrics

The frozen evaluation protocol is:

| Setting | Value |
|---|---|
| Decoding | greedy, one beam |
| Maximum generated tokens | 128 |
| Forward action | 0.25 m |
| Turn unit | 15 degrees |
| Forward budget | 2 actions per VLM call |
| Maximum episode actions | 500 |
| Success radius | 3 m geodesic distance |
| Turn-Cycle Verifier | disabled |
| Historical visual budget | at most 8 GETM anchors |
| GETM point budget | 8 points per active anchor |
| GETM sampling distance | 0.5 m |
| Current observations | 0-degree horizontal RGB + 35-degree trajectory canvas |
| Camera | 640 x 480, 90-degree HFOV |
| Random decoding | disabled |

Run both validation sets sequentially on eight GPUs:

~~~bash
CANVAS_VLN_GPUS=8 bash scripts/evaluate_val_unseen.sh
~~~

Run either dataset independently:

~~~bash
CANVAS_VLN_GPUS=8 bash scripts/evaluate.sh configs/eval_r2r_val_unseen.yaml
CANVAS_VLN_GPUS=8 bash scripts/evaluate.sh configs/eval_rxr_en_val_unseen.yaml
~~~

Evaluation is episode-resumable. Re-running the same command reads all rank JSONL
files, skips completed episodes, and redistributes the remaining episodes.

The merged outputs are:

~~~text
results/eval/canvas_vln/
├── r2r_val_unseen/val_unseen/
│   ├── episodes.jsonl
│   ├── summary.json
│   └── trajectories/
└── rxr_en_val_unseen/val_unseen/
    ├── episodes.jsonl
    ├── summary.json
    ├── summary_reachable.json
    └── trajectories/
~~~

**summary.json** contains TL, NE, OS, SR, SPL, nDTW, and SDTW. For RxR,
**summary_reachable.json** is the primary result: it applies the same pre-frozen
99-episode exclusion list to every method. Those episodes share scene
**oLBMNvg9in8**, where the provided navmesh places the start and goal in different
connected components. The full 3,669-episode conservative result remains in
**summary.json**.

Do not replace geodesic distance with Euclidean distance, repair the navmesh, or
select exclusions from model outputs. These changes produce metrics that are not
comparable to the reported protocol.

## Output protocol

The model must return exactly one of:

~~~text
[(u1,v1),(u2,v2),...]
TURN_LEFT n
TURN_RIGHT n
STOP
~~~

Pixel coordinates always refer to the current trajectory canvas, never the
horizontal RGB image. The controller projects valid waypoints through depth,
rejects unsafe geometry, and executes at most the configured forward budget before
requesting another prediction.

## License

This code is released under the [MIT License](LICENSE). During anonymous review,
the copyright holder is listed as "Anonymous Authors" and will be updated after
the review period. Third-party software, models, and datasets remain subject to
their respective licenses and terms of use.

## Citation

Citation information will be added after the anonymous review period.

## Acknowledgements

Canvas-VLN uses code, model implementations, and evaluation infrastructure from
the following open-source projects:

- [InternNav](https://github.com/InternRobotics/InternNav) provides the VLN-CE
  evaluation scaffold and frozen navigation configuration used by this release.
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) provides the multimodal backbone.
- [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) and
  [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) provide the
  embodied-navigation task API and simulator.

We thank the authors and maintainers of these projects. Please follow their
respective licenses and citation requirements when using this repository.
