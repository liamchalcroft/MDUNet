# MDUNet

This repository contains the code for the 3D U-Net with large-kernel attention (LKA) blocks described in [Large-kernel Attention for Efficient and Robust Brain Lesion Segmentation](https://arxiv.org/abs/2308.07251) (Medical Imaging meets NeurIPS 2023 workshop). It was also used for submissions to the MICCAI 2022 BrainLes ISLES and ATLAS challenges. The abstracts for the ATLAS submissions are in `grand-challenge/atlas-abstracts/`.

The repository started as a fork of the [NVIDIA nnU-Net implementation for PyTorch](https://github.com/NVIDIA/DeepLearningExamples/tree/master/PyTorch/Segmentation/nnUNet), so its layout, data pipeline and command-line options follow that project. The NVIDIA documentation is the best reference for anything not covered here.

## What is in the repository

- `nnunet/model.py` defines `MDUNet`, a modified version of MONAI's `DynUNet`. Setting `md_encoder=True` or `md_decoder=True` replaces the convolutional blocks in the encoder or decoder with `MDBlock` modules.
- `nnunet/modules.py` defines `MDBlock`. Each block applies a strided overlapping patch embedding (a 3D convolution) followed by transformer-style units. Each unit contains an attention module built around LKA (a 5x5x5 depthwise convolution, a 7x7x7 depthwise convolution with dilation 3 and a pointwise convolution, whose output is multiplied with the input) and a convolutional feed-forward module.
- `main.py` trains, evaluates and runs prediction with PyTorch Lightning. The `--md_encoder` and `--md_decoder` flags turn on the LKA blocks, and `--swin` uses MONAI's `SwinUNETR` instead.
- `preprocess.py` and `data_preprocessing/` prepare datasets, and `data_loading/` loads them with NVIDIA DALI. Task codes are listed in `data_preprocessing/configs.py` (for example `13` for ATLAS 2022 and `15` for ISLES 2022).
- `scripts/` contains wrappers for training, inference, ensembling and benchmarking.
- `triton/` and `notebooks/` come from the upstream NVIDIA project and have not been changed in this repository.

## Installation

The `Dockerfile` builds on the NGC PyTorch 21.11 container and installs `requirements.txt` and MONAI 0.8.1:

```bash
git clone https://github.com/liamchalcroft/MDUNet.git
cd MDUNet
docker build -t mdunet .
docker run --gpus all -it --rm \
    -v /path/to/data:/data \
    -v /path/to/results:/results \
    mdunet:latest /bin/bash
```

The container's working directory is `/workspace/nnunet_pyt`, and `main.py` uses `/data` and `/results` as its default data and results paths.

Note that `nnunet/nn_unet.py` imports `SwinUNETR`, which MONAI 0.8.1 does not provide, so `main.py` fails to import with the version the Dockerfile installs. MONAI 0.9.0 provides `SwinUNETR` and works with the model example below, but the full training pipeline has not been re-tested with it. To try it, run `pip install monai==0.9.0 --no-dependencies` inside the container.

## Usage

### Using the model on its own

The model only needs PyTorch and MONAI. The example below was checked with Python 3.9, PyTorch 1.13.1 and MONAI 0.8.1, 0.9.0 and 0.9.1.

```python
import torch
from nnunet.model import MDUNet

kernels = [[3, 3, 3]] * 5
strides = [[1, 1, 1]] + [[2, 2, 2]] * 4

model = MDUNet(
    3,              # spatial dimensions
    1,              # input channels
    2,              # output channels
    kernels,
    strides,
    strides[1:],    # upsampling kernel sizes
    img_size=64,
    md_encoder=True,
    md_decoder=True,
)
out = model(torch.rand(1, 1, 64, 64, 64))
print(out.shape)  # torch.Size([1, 2, 64, 64, 64])
```

### Training pipeline

Preprocessing reads a dataset in the Medical Segmentation Decathlon layout (a folder containing `dataset.json`) from the folder named for the task in `data_preprocessing/configs.py`, and writes the result to `<results>/<task>_<dim>d`. For example, for ATLAS 2022 (task `13`) stored in `/data/ATLAS2022`:

```bash
python preprocess.py --task 13 --dim 3 --data /data --results /data
python scripts/train.py --task 13 --dim 3 --fold 0 --gpus 1 --amp --mde \
    --data /data/13_3d --results /results
```

`scripts/train.py` builds a `main.py` command. Its `--mde` and `--mdd` flags map to `--md_encoder` and `--md_decoder`. Run `python main.py --help` for the full list of options.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{chalcroft2023lka,
  title={Large-kernel Attention for Efficient and Robust Brain Lesion Segmentation},
  author={Chalcroft, Liam and Pereira, Ruben Louren{\c{c}}o and Brudfors, Mikael and Kayser, Andrew S. and D'Esposito, Mark and Price, Cathy J. and Pappas, Ioannis and Ashburner, John},
  booktitle={Medical Imaging meets NeurIPS 2023 Workshop},
  year={2023},
  eprint={2308.07251},
  archivePrefix={arXiv}
}
```

## License

This repository is released under the Apache License 2.0. See [LICENSE](LICENSE). Most of the Python files keep the NVIDIA copyright headers from the original implementation.
