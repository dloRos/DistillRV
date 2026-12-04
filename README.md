# DistillRV

Gait recognition, a non-invasive and contactless biometric technology, has shown great potential for human identification. However, traditional single-modal deep learning methods often suffer from performance degradation under limited training data. To address this, we leverage multimodal data to augment single-sample information and transferring local structural knowledge into global representations via distillation to enhance discriminability under data scarcity. Therefore, we propose DistillRV, a novel radar-vision multimodal fusion framework based on the knowledge distillation method, which employs intra-modal distillation to combine global-local features and cross-modal distillation for small-sample radar-vision fusion. Processed multimodal data are fed into a residual-attention hybrid network, followed by centroid-distance embedding. Training utilizes a joint loss that combines distillation and cross-entropy losses, while testing employs the Euclidean distance between samples and class centroids. Furthermore, cross-domain transfer learning on public datasets enhances small-sample adaptation. Through its innovative network architecture and integrated loss function, DistillRV achieves state-of-the-art performance in small-sample gait retrieval. Experimental results on public datasets demonstrate superior accuracy compared to existing advanced methods under small-sample scenarios.

This repository contains the algorithm implementation and the scripts that run it. The repository is under construction and will be updated with additional material as it becomes available.

## Installation

Run the commands from the directory containing this README. Use Python 3.9 or later. For GPU training, install a matching pair of PyTorch and torchvision builds for your CUDA environment first. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```sh
python -m pip install -r requirements.txt
python -m gait_fusion --help
```

## Usage

```sh
python -m gait_fusion pretrain --mini-imagenet data/mini-imagenet/train --radar data/source/radar --silhouette data/source/silhouette
python -m gait_fusion train --radar data/target/train/radar --silhouette data/target/train/silhouette --init checkpoints/pretrain.safetensors
python -m gait_fusion test --radar data/target/test/radar --silhouette data/target/test/silhouette --checkpoint checkpoints/train.safetensors
```

The three stages run in order: source pretraining, target training with enrollment, and evaluation on the held-out queries.

## Data layout

Supply prepared images cropped to the gait region. Raw radar processing, video segmentation and GEI construction precede this pipeline. Use one subdirectory per identity in each gait collection and one per image class in the Mini-ImageNet training split.

```text
data/
  mini-imagenet/train/          one directory per image class
  source/
    radar/
    silhouette/
  target/
    train/
      radar/person_01/          radar_01.jpg, radar_02.jpg
      silhouette/person_01/     gei_01.png, gei_02.png
    test/
      radar/person_01/          radar_03.jpg, ..., radar_11.jpg
      silhouette/person_01/     gei_03.png, ..., gei_11.png
```

- **Source data.** Use MMRGait-1.0 for radar and CASIA-B for vision. Organize each collection by identity.
- **Target data.** Match identity folder names and recording IDs across modalities. The recording ID is the filename stem after an optional `radar_`, `gei_` or `silhouette_` prefix. For example, `radar_03.jpg` and `gei_03.png` identify the same capture. Use zero-padded IDs to preserve capture order when sorting. Keep test recordings disjoint from the training pool.

## Training objective

Training combines fused classification cross-entropy with within-modality and cross-modal distillation losses, with the local patches supervising the global embeddings of the same capture. The exact form is given in the paper.

## License

The license for this code will be released together with the paper.
