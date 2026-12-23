# AnyTalk — Character-specific Fine-tuning

![AnyTalk teaser](anytalk_teaser.png)

**Bring an arbitrary 3D character to life from speech—without collecting an
animated character dataset.**

This repository contains the Character-specific Fine-tuning (CsF) and temporal
inference code from *AnyTalk: Speech Animation for Arbitrary Characters
Leveraging a Video Generation Model*. CsF adapts the spatial appearance prior of
[Hallo](https://github.com/fudan-generative-vision/hallo) from static
blendshape renders while preserving its pretrained audio and temporal motion
priors.

## Highlights

- Character adaptation from frontal, single-blendshape renders
- No target-character animation sequence required
- Speech-driven temporal generation with separate pose, expression, and lip controls
- Compact release containing only the training, preprocessing, and inference code

![AnyTalk method overview](overview.png)

## Setup

The tested environment uses Python 3.10 and CUDA 12.1.

```bash
conda create -n anytalk-csf python=3.10
conda activate anytalk-csf
pip install -r requirements.txt
pip install -e .
sudo apt-get install ffmpeg libgl1
```

Download the [Hallo weights](https://huggingface.co/fudan-generative-ai/hallo)
and arrange them as follows:

```text
pretrained_models/
├── audio_separator/Kim_Vocal_2.onnx
├── face_analysis/
├── hallo-net/net.pth
├── motion_module/mm_sd_v15_v2.ckpt
├── sd-vae-ft-mse/
├── stable-diffusion-v1-5/
└── wav2vec/wav2vec2-base-960h/
```

## Run CsF

### 1. Prepare static temporal data

Render one frontal image per blendshape, then convert and preprocess the renders:

```bash
python scripts/create_static_videos.py \
  --input-dir /path/to/blendshape_renders \
  --output-dir data/target_character/videos

python -m scripts.data_preprocess \
  --input_dir data/target_character/videos --step 1
python -m scripts.data_preprocess \
  --input_dir data/target_character/videos --step 2
python scripts/extract_meta_info_stage2.py \
  --root_path data/target_character --dataset_name target_character
```

### 2. Fine-tune the character

In [csf.yaml](configs/train/csf.yaml), replace `data/target_character_stage2.json` with the generated metadata path and `data/target_character/images/0000/0001.png` with your reference image. Set `exp_name` for the character, then run:

```bash
accelerate launch --config_file accelerate_config.yaml \
  scripts/train_csf.py --config configs/train/csf.yaml
```

Checkpoints are written to
`outputs/csf/target_character/modules/net-{step}.pth`.

### 3. Animate from speech

The example assumes `exp_name: target_character` and `max_train_steps: 100`. Adjust `--net_dir` to point to a saved checkpoint from your run.

```bash
python scripts/inference.py \
  --source_image /path/to/reference.png \
  --driving_audio /path/to/speech.wav \
  --net_dir outputs/csf/target_character/modules/net-100.pth \
  --output outputs/inference/result.mp4
```

| Motion control | Inference flag | Default |
| --- | --- | ---: |
| Head pose | `--pose_weight` | 0.0 |
| Facial expression | `--face_weight` | 1.0 |
| Lip motion | `--lip_weight` | 2.0 |

## Notes

This implementation is derived from Hallo and AnyMoLe.

## Citation

If you find this work useful, please cite:
*AnyTalk: Speech Animation for Arbitrary Characters Leveraging a Video Generation Model*, IEEE Transactions on Visualization and Computer Graphics, 2026. https://doi.org/10.1109/TVCG.2026.3725254
