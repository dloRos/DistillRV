"""Sample radar and silhouette episodes and extract local patches."""

import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch import Tensor
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.transforms import InterpolationMode


@dataclass
class Episode:
    """Whole images have axes (way, sample, channel, height, width), support first.

    Training also includes six local views per query. Their axes are
    (view, way, query, channel, height, width). A single-capture episode
    stores one whole image per class and uses it for both training roles.
    """

    radar: Tensor
    silhouette: Tensor
    shots: int
    radar_patches: Optional[Tensor] = None
    silhouette_patches: Optional[Tensor] = None
    single_capture: bool = False
    identities: tuple[str, ...] = ()


def _index_images(root: Path, required: int) -> dict[str, list[str]]:
    folder = ImageFolder(str(root))
    by_identity = {name: [] for name in folder.classes}
    for path, label in folder.samples:
        by_identity[folder.classes[label]].append(path)
    for name, paths in by_identity.items():
        if len(paths) < required:
            raise ValueError(
                f"{root / name} contains {len(paths)} images. "
                f"Each identity needs at least {required} for one episode."
            )
    return by_identity


def _recordings(paths: list[str]) -> dict[str, str]:
    """Index one identity's recordings by filename stem, ignoring modality prefixes."""
    recordings = {}
    for path in paths:
        stem = Path(path).stem
        prefix, _, suffix = stem.partition("_")
        key = suffix if prefix.lower() in {"radar", "gei", "silhouette"} and suffix else stem
        if key in recordings:
            raise ValueError(f"Duplicate recording ID {key!r} in {recordings[key]} and {path}.")
        recordings[key] = path
    return recordings


def _jitter_global(image: Image.Image) -> Image.Image:
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = enhancer(image).enhance(random.uniform(0.6, 1.4))
    return image


def _blur(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 2.0)))


class EpisodeSampler:
    """Sample paired identity classes, or independent classes for source pretraining."""

    def __init__(
        self,
        radar_root: Path,
        silhouette_root: Path,
        *,
        ways: int,
        shots: int,
        queries: int,
        training: bool,
        independent_classes: bool = False,
        single_capture: bool = False,
        image_size: int = 224,
        patch_size: int = 96,
    ) -> None:
        if ways < 2 or min(queries, image_size, patch_size) < 1:
            raise ValueError("Use at least two ways and positive query counts and image sizes.")
        if shots < 0 or (training and shots == 0):
            raise ValueError("Use a positive support count for training or zero for query-only testing.")
        if independent_classes and not training:
            raise ValueError("Evaluation requires matching identities across modalities.")
        if single_capture and (
            not training or independent_classes or shots != 1 or queries != 1
        ):
            raise ValueError(
                "Single-capture episodes require target training with one support and one query."
            )
        self.ways = ways
        self.shots = shots
        self.queries = queries
        self.training = training
        self.independent_classes = independent_classes
        self.single_capture = single_capture
        self.patch_size = patch_size

        self.images_per_class = 1 if single_capture else shots + queries
        self.radar = _index_images(Path(radar_root), self.images_per_class)
        self.silhouette = _index_images(Path(silhouette_root), self.images_per_class)
        if min(len(self.radar), len(self.silhouette)) < ways:
            raise ValueError(f"Each modality needs at least {ways} identity folders.")
        if not independent_classes:
            self._align_target_recordings()

        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        resize = transforms.Resize((image_size, image_size), InterpolationMode.BILINEAR)
        self.evaluation_transform = transforms.Compose([resize, self.to_tensor])
        if training:
            self.global_transform = transforms.Compose(
                [
                    resize,
                    _jitter_global,
                    transforms.RandomHorizontalFlip(),
                    self.to_tensor,
                ]
            )
        else:
            self.global_transform = self.evaluation_transform
        self.silhouette_patch_transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomApply([_blur], p=0.5),
                self.to_tensor,
            ]
        )

    def _align_target_recordings(self) -> None:
        if self.radar.keys() != self.silhouette.keys():
            raise ValueError("Radar and silhouette identity folder names must match.")
        for identity in self.radar:
            radar = _recordings(self.radar[identity])
            silhouette = _recordings(self.silhouette[identity])
            if radar.keys() != silhouette.keys():
                raise ValueError(
                    f"Recording IDs differ for {identity!r}. Radar only: "
                    f"{sorted(radar.keys() - silhouette.keys())}. Silhouette only: "
                    f"{sorted(silhouette.keys() - radar.keys())}."
                )
            keys = sorted(radar)
            if self.training:
                # Fix both the recording budget and the support/query split for the run.
                keys = random.sample(keys, self.images_per_class)
            elif self.shots == 0 and len(keys) != self.queries:
                raise ValueError(
                    f"Query-only testing expects exactly {self.queries} paired recordings "
                    f"for {identity!r}. Found {len(keys)}. Set --shots to skip leading "
                    "enrollment images, or supply a query-only split and set --queries "
                    "to the number of held-out recordings per identity."
                )
            self.radar[identity] = [radar[key] for key in keys]
            self.silhouette[identity] = [silhouette[key] for key in keys]

    def _patches(self, image: Image.Image, radar: bool) -> Tensor:
        # Spectrograms are sliced along time, silhouettes across a 3-by-2 grid.
        rows, columns = (1, 6) if radar else (3, 2)
        size = self.patch_size
        canvas = transforms.functional.resize(
            image, [rows * size, columns * size], InterpolationMode.BILINEAR
        )
        transform = self.to_tensor if radar else self.silhouette_patch_transform
        patches = []
        for row in range(rows):
            for column in range(columns):
                left, top = column * size, row * size
                patch = canvas.crop((left, top, left + size, top + size))
                patches.append(transform(patch))
        return torch.stack(patches)

    def _read_modality(
        self, selections: list[list[str]], radar: bool
    ) -> tuple[Tensor, Optional[Tensor]]:
        global_images, query_patches = [], []
        for selected in selections:
            class_images, class_patches = [], []
            for index, path in enumerate(selected):
                with Image.open(path) as source:
                    image = source.convert("RGB")
                    class_images.append(self.global_transform(image))
                    if self.training and (self.single_capture or index >= self.shots):
                        class_patches.append(self._patches(image, radar))
            global_images.append(torch.stack(class_images))
            if class_patches:
                query_patches.append(torch.stack(class_patches, dim=1))
        patches = torch.stack(query_patches, dim=1) if query_patches else None
        return torch.stack(global_images), patches

    def enrollment_batches(self) -> Iterator[tuple[str, Tensor, Tensor]]:
        """Yield fixed target captures with the evaluation transform, support first."""
        if self.independent_classes or not self.training:
            raise ValueError("Build enrollment centroids from a target training split.")

        def load_images(paths: list[str]) -> Tensor:
            images = []
            for path in paths:
                with Image.open(path) as source:
                    images.append(self.evaluation_transform(source.convert("RGB")))
            return torch.stack(images)

        for identity in sorted(self.radar):
            radar = load_images(self.radar[identity])
            silhouette = load_images(self.silhouette[identity])
            yield identity, radar, silhouette

    def sample(self) -> Episode:
        """Draw identities and their images for one episode."""
        radar_ids = random.sample(list(self.radar), self.ways)
        if self.independent_classes:
            silhouette_ids = random.sample(list(self.silhouette), self.ways)
            radar_paths = [random.sample(self.radar[i], self.images_per_class) for i in radar_ids]
            silhouette_paths = [
                random.sample(self.silhouette[i], self.images_per_class) for i in silhouette_ids
            ]
        else:
            radar_paths = [self.radar[i][:self.images_per_class] for i in radar_ids]
            silhouette_paths = [self.silhouette[i][:self.images_per_class] for i in radar_ids]

        radar, radar_patches = self._read_modality(radar_paths, radar=True)
        silhouette, silhouette_patches = self._read_modality(silhouette_paths, radar=False)
        return Episode(
            radar,
            silhouette,
            self.shots,
            radar_patches,
            silhouette_patches,
            self.single_capture,
            tuple(radar_ids) if not self.independent_classes else (),
        )
