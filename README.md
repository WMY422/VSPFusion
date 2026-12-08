<div align="center">
  <table>
    <tr>
      <td align="center" valign="middle" width="120">
        <a href="asset/logo_01.png"><img src="asset/logo_01.png" width="96" alt="VPFusion logo"></a>
      </td>
      <td align="left" valign="middle">
        <h1>[AAAI 2027] Seeing Degradations: Visual Prompt-Guided Diffusion for Degradation-Robust Infrared and Visible Image Fusion</h1>
      </td>
    </tr>
  </table>
  <p><b>Official implementation</b></p>
</div>

This repository provides the core implementation of VPFusion, a two-stage framework for infrared-visible image fusion in the presence of diverse and compound degradations. Stage I learns visual degradation prompts; Stage II uses the prompts to guide diffusion-based fusion and coordinate degradation-specific noise predictions.

## Method Overview

VPFusion first learns degradation-aware visual prompts, then uses them to guide diffusion-based infrared-visible fusion. The overview figure summarizes the motivation and the two-stage design.

<p align="center">
  <a href="asset/firstpic_row_01.png"><img src="asset/firstpic_row_01.png" alt="VPFusion overview" width="100%"></a>
</p>

### Two-Stage Framework

Stage I learns visual prompts that represent degradation type and spatial strength. In Stage II, these prompts guide the activated restoration decoders and the fusion process.

<p align="center">
  <a href="asset/pipeline-withoutCA_01.png"><img src="asset/pipeline-withoutCA_01.png" alt="VPFusion two-stage framework" width="100%"></a>
</p>

### Conflict-Aware Noise Coordination

CNCM evaluates pairwise compatibility between decoder noise predictions and combines them with prompt responses to produce spatially adaptive coordination weights.

<p align="center">
  <a href="asset/CNCM_01.png"><img src="asset/CNCM_01.png" alt="Conflict-Aware Noise Coordination Mechanism" width="92%"></a>
</p>

## Installation

Use Python 3.10 or 3.11 with a compatible PyTorch/CUDA installation, then install the project dependencies:

```bash
pip install -r requirements.txt
```

Prepare paired infrared and visible image folders. Images are matched by filename; infrared inputs are grayscale and visible inputs are RGB. The training and evaluation datasets are not bundled with this repository.

## Checkpoints

Model weights are intentionally not included in this repository. To run inference, place the corresponding checkpoints at `checkpoints/stage1_latest.pth` and `checkpoints/stage2_final.pth`, or pass your own checkpoint paths through the test commands.

## Training

### Stage I: Visual Prompt Learning

Stage I synthesizes single-degradation inputs from clean paired training images and learns degradation-related prompts.

```bash
python s1/train.py --mode single_image --ir_dir /data/train/ir --vi_dir /data/train/vis --save_dir runs/stage1 --epochs 200 --batch 8 --lr 1e-4
```

### Stage II: Prompt-Guided Fusion

Stage II trains the diffusion fusion model using the Stage I checkpoint.

```bash
python s2/train_curriculum.py --ir_dir /data/train/ir --vi_dir /data/train/vis --stage1_ckpt runs/stage1/best.pth --save_dir runs/stage2 --epochs 240 --batch 16 --max_active 3 --step_number 3
```

Training starts a new run by default. To resume Stage II, add `--resume path/to/latest.pth`.

## Testing

### Stage I: Degradation Recognition

The evaluator synthesizes labeled single-degradation samples from held-out clean image pairs and reports accuracy, macro precision, recall, and F1, with per-degradation results saved to CSV.

```bash
python s1/test.py --ckpt checkpoints/stage1_latest.pth --ir_dir /data/test/ir --vi_dir /data/test/vis --out_csv outputs/stage1_metrics.csv --samples 2000 --device cuda:0
```

### Stage II: Automatic Routing

Use the final fusion checkpoint and Stage I prompt model to predict degradation channels from each test pair.

```bash
python s2/test.py --ckpt checkpoints/stage2_final.pth --stage1_ckpt checkpoints/stage1_latest.pth --ir_dir /data/test/ir --vi_dir /data/test/vis --out_dir outputs/final_auto --route_mode stage1 --device cuda:0
```

### Stage II: Specified Degradations

For controlled single- or compound-degradation evaluation, set `--route_mode fixed`. Separate multiple degradation identifiers with `+`.

```bash
# Single degradation
python s2/test.py --ckpt checkpoints/stage2_final.pth --stage1_ckpt checkpoints/stage1_latest.pth --ir_dir /data/test/ir --vi_dir /data/test/vis --out_dir outputs/rain --route_mode fixed --fixed_degs vi_rain --device cuda:0

# Compound degradation
python s2/test.py --ckpt checkpoints/stage2_final.pth --stage1_ckpt checkpoints/stage1_latest.pth --ir_dir /data/test/ir --vi_dir /data/test/vis --out_dir outputs/rain_haze --route_mode fixed --fixed_degs vi_rain+vi_haze --device cuda:0
```

Supported identifiers: `vi_noise`, `vi_rain`, `vi_haze`, `vi_lowlight`, `vi_blur`, `vi_overlight`, `vi_snow`, `ir_noise`, `ir_stripnoise`, and `ir_lowcontrast`. The number of fixed channels must not exceed the active-channel limit configured by the Stage II checkpoint. Test outputs contain fused images and `route_predictions.csv`.

## Acknowledgements

We thank the authors of ControlFusion for the degradation data synthesis approach and the authors of DRFusion for the diffusion-based fusion baseline.

## License

No license was identified in the source material used to assemble this repository. Please review `LICENSE_STATUS.md` and resolve third-party code, dataset, and checkpoint licensing before public redistribution.
