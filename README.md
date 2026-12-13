# CF2Seg

**Grounding Radiology Report Findings into Medical Image Segmentation**

CF2Seg is a report-guided chest radiograph segmentation framework using RAD-DINO, CXR-BERT, lightweight visual and textual adapters, multi-scale cross-modal fusion and a segmentation decoder.

![Framework overview](assets/framework.png.png)

## Installation

Python 3.9 or 3.10 and a CUDA-enabled PyTorch installation are recommended. The training and evaluation scripts require CUDA. The original dependency versions are retained where applicable; choose a PyTorch build compatible with your GPU and CUDA driver.

```bash
conda create -n cf2seg python=3.9 -y
conda activate cf2seg
pip install -r requirements.txt
```

## Pretrained encoders and checkpoints

Set `TRAIN.cxr_bert_model` in `config/CF2Seg_config.yaml` to the CXR-BERT model ID (`microsoft/BiomedVLP-CXR-BERT-specialized`) or an existing local copy of that encoder. The original tokenizer is loaded from the same official model ID. Internet access or a populated Hugging Face cache is required. The encoder uses Hugging Face custom model code (`trust_remote_code=True`); review that code before using it.

Set `TRAIN.dino_pretrain` to the **original compatible RAD-DINO backbone safetensors file** (default: `pretrain/backbone_compatible.safetensors`). It must use the local DINOv2 implementation's parameter naming and register-token layout; an unconverted Hugging Face checkpoint is not a drop-in replacement. This archive does not include encoder weights, a conversion script, or a trained segmentation checkpoint. Use the same backbone file and model configuration as the original experiment.

## Dataset layout

Set `DATA.data_root` to your dataset directory. CSV files require `Image` and `Description` columns. `Image` is the mask filename. When it starts with `mask_`, that prefix is removed to find the corresponding image; otherwise the same filename is used in both folders. Masks should be grayscale binary PNGs (0/255). Missing image/mask pairs are filtered during dataset initialization.

```text
datasets/cxr/
├── Train_Folder/
│   ├── Train_text.csv
│   ├── img/
│   └── mask/
├── Val_Folder/
│   ├── Val_text.csv
│   ├── img/
│   └── mask/
└── Test_Folder/
    ├── Test_text.csv
    ├── img/
    └── mask/
```

Patient-level clinical data are not distributed with this repository. Public datasets should be obtained from their original sources.

## Training

Single GPU:

```bash
python train.py --config config/CF2Seg_config.yaml
```

Multi-GPU (example):

```bash
torchrun --nproc_per_node=2 train.py --config config/CF2Seg_config.yaml
```

Use `--opts DATA.data_root /path/to/data TRAIN.dino_pretrain /path/to/backbone_compatible.safetensors` at the end of a training or evaluation command to override these paths without editing the YAML file.

## Load existing weights

The CF2Seg class retains the original segmentation model's submodule and parameter names. The loader supports the original training checkpoint (`state_dict`, optimizer, scheduler, scaler and epoch metadata), a raw state dictionary, `model` or `model_state_dict` wrappers, and `module.` prefixes from distributed training. Standard tensor-only `.safetensors` files are also accepted for weight initialization and inference. The original `best_model.pth` and `last_model.pth` names remain valid.

Weights-only initialization (new optimizer and schedule):

```bash
python train.py --config config/CF2Seg_config.yaml --load-weights /path/to/best_model.pth
```

Resume (original full training checkpoint):

```bash
python train.py --config config/CF2Seg_config.yaml --resume /path/to/last_model.pth
```

Evaluation, inference and resume require exact key and tensor-shape matches. Training weights-only initialization is also strict by default; `--allow-partial-load` is an explicit opt-in to missing/unexpected keys, but never ignores incompatible shapes. A mismatch should be investigated rather than bypassed. Full pickled model objects are not supported; use state-dict checkpoints. Use a matching original configuration for architecture-affecting settings.

## Evaluation

```bash
python test.py --config config/CF2Seg_config.yaml \
  --checkpoint /path/to/best_model.pth --split test --save-predictions
```

## Inference

Single image (no ground-truth mask required):

```bash
python inference.py --config config/CF2Seg_config.yaml \
  --checkpoint /path/to/best_model.pth --mode single \
  --image /path/to/image.png --text "Right lower lobe opacity." \
  --output-dir inference_results
```

Dataset visualization:

```bash
python inference.py --config config/CF2Seg_config.yaml \
  --checkpoint /path/to/best_model.pth --mode dataset --split test --num-samples 10
```

Single-image inference saves a probability map and binary mask at the input image's original resolution. The dataset mode uses the original preprocessing and visualization pipeline.

## Reproducibility notes

The default training configuration retains the original implementation's enabled contrastive learning and disabled dynamic loss weighting. With dynamic weighting disabled, the actual BCE/Dice/contrastive coefficients are 0.5/0.5/1.0, regardless of the legacy `LOSS.bce_weight` and `LOSS.dice_weight` settings. These settings are preserved rather than changing the original training objective. Architecture, preprocessing, and model parameter names are retained. Only checkpoint handling, public paths, and single-image inference have been intentionally updated.

Run checkpoint utility tests with:

```bash
python -m unittest discover -s tests -v
```

The archive contains no real segmentation checkpoint; the tests use synthetic state dictionaries. End-to-end reproducibility requires the original pretrained files, matching configuration and dataset.

## License

The repository's existing MIT license is retained. The vendored DINOv2-derived source preserves its original Meta copyright and Apache-2.0 notices; see `model/dinov2/LICENSE`. Encoder weights and external datasets are governed by their respective licenses and terms.
