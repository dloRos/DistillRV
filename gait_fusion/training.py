"""Train radar and silhouette encoders with prototype classification and distillation."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from .data import Episode
from .models import prototype_logits


def pretrain_backbone(
    encoders: nn.ModuleDict,
    root: Path,
    transform: Callable[[Image.Image], Tensor],
    epochs: int = 150,
    learning_rate: float = 1e-4,
) -> None:
    """Pretrain the shared Mini-ImageNet backbone and initialize all four encoders."""
    dataset = ImageFolder(str(root), transform=transform)
    if len(dataset.classes) < 2:
        raise ValueError("Mini-ImageNet training needs at least two class folders.")
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    backbone = encoders["radar"].train()
    device = next(backbone.parameters()).device
    classifier = nn.Sequential(backbone, nn.Linear(512, len(dataset.classes)).to(device))
    optimizer = torch.optim.Adam(classifier.parameters(), lr=learning_rate)
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(classifier(images.to(device)), labels.to(device))
            if not torch.isfinite(loss).item():
                raise FloatingPointError("Mini-ImageNet training produced a non-finite loss.")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.numel()
        print(f"Mini-ImageNet epoch {epoch}/{epochs}  loss {total_loss / len(dataset):.4f}")

    state = backbone.state_dict()
    for name in ("radar_local", "silhouette", "silhouette_local"):
        encoders[name].load_state_dict(state)


@dataclass
class _ModalityOutput:
    support: Tensor
    query: Tensor
    image_logits: Tensor
    patch_log_probabilities: Tensor


def _encode_modality(
    encoder: nn.Module,
    patch_encoder: nn.Module,
    attention: nn.Module,
    images: Tensor,
    patches: Tensor,
    shots: int,
    single_capture: bool = False,
) -> _ModalityOutput:
    ways, samples = images.shape[:2]
    device = next(encoder.parameters()).device
    features = encoder(images.flatten(0, 1).to(device)).reshape(ways, samples, -1)
    support = features[:, :shots]
    query = support if single_capture else features[:, shots:]

    views, patch_ways, queries = patches.shape[:3]
    if (patch_ways, queries) != query.shape[:2]:
        raise ValueError("Local views must belong to the same classes and queries as the images.")
    patch_features = patch_encoder(patches.flatten(0, 2).to(device))
    tokens = patch_features.reshape(views, ways * queries, -1)
    attended = attention(tokens).reshape(views, ways, queries, -1)
    image_logits = prototype_logits(support, query)
    patch_probabilities = prototype_logits(support, attended).softmax(dim=-1)
    patch_log_probabilities = (patch_probabilities + 1e-8).log()
    return _ModalityOutput(support, query, image_logits, patch_log_probabilities)


def _view_loss(image_probabilities: Tensor, patch_log_probabilities: Tensor) -> Tensor:
    """Average the global-to-local cross-entropy across all views of each query."""
    return -(image_probabilities * patch_log_probabilities).sum(dim=-1).mean()


class EpisodicTrainer:
    """Train independent source branches or a paired target recognition model."""

    def __init__(
        self,
        encoders: nn.ModuleDict,
        learning_rate: float,
        momentum: float,
        intra_weight: float,
        cross_weight: float,
        gamma1: float = 1.0,
        gamma2: float = 1.0,
    ) -> None:
        self.encoders = encoders.train()
        self.momentum = momentum
        self.intra_weight = intra_weight
        self.cross_weight = cross_weight
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.optimizer = torch.optim.Adam(encoders.parameters(), lr=learning_rate)

    @torch.no_grad()
    def _update_patch_encoder(self, encoder: nn.Module, patch_encoder: nn.Module) -> None:
        for source, target in zip(encoder.parameters(), patch_encoder.parameters()):
            target.lerp_(source, 1.0 - self.momentum)

    def train_episode(self, episode: Episode, *, pretraining: bool = False) -> tuple[float, float]:
        """Update all six modules and report the loss and global query accuracy."""
        if episode.radar_patches is None or episode.silhouette_patches is None:
            raise ValueError("Training episodes must include local query patches.")
        self.optimizer.zero_grad(set_to_none=True)
        radar = _encode_modality(
            self.encoders["radar"],
            self.encoders["radar_local"],
            self.encoders["radar_attention"],
            episode.radar,
            episode.radar_patches,
            episode.shots,
            episode.single_capture,
        )
        silhouette = _encode_modality(
            self.encoders["silhouette"],
            self.encoders["silhouette_local"],
            self.encoders["silhouette_attention"],
            episode.silhouette,
            episode.silhouette_patches,
            episode.shots,
            episode.single_capture,
        )

        ways, queries = radar.query.shape[:2]
        labels = torch.arange(ways, device=radar.query.device).repeat_interleave(queries)
        radar_prob = radar.image_logits.softmax(dim=-1)
        silhouette_prob = silhouette.image_logits.softmax(dim=-1)
        intra_loss = _view_loss(radar_prob, radar.patch_log_probabilities)
        intra_loss = intra_loss + self.gamma1 * _view_loss(
            silhouette_prob, silhouette.patch_log_probabilities
        )
        if pretraining:
            # Class indices refer only to identities within each source dataset.
            global_scores = (radar.image_logits, silhouette.image_logits)
            loss = self.intra_weight * intra_loss
        else:
            fused_support = (radar.support + silhouette.support) * 0.5
            fused_query = (radar.query + silhouette.query) * 0.5
            global_scores = (prototype_logits(fused_support, fused_query),)
            cross_loss = _view_loss(radar_prob, silhouette.patch_log_probabilities)
            cross_loss = cross_loss + self.gamma2 * _view_loss(
                silhouette_prob, radar.patch_log_probabilities
            )
            loss = self.intra_weight * intra_loss + self.cross_weight * cross_loss

        accuracies = []
        for scores in global_scores:
            logits = scores.flatten(0, 1)
            loss = loss + F.cross_entropy(logits, labels)
            accuracies.append(logits.argmax(dim=-1).eq(labels).float().mean())
        if not torch.isfinite(loss).item():
            raise FloatingPointError("The episode produced a non-finite training loss.")
        loss.backward()
        self.optimizer.step()
        for modality in ("radar", "silhouette"):
            self._update_patch_encoder(self.encoders[modality], self.encoders[f"{modality}_local"])

        return loss.item(), torch.stack(accuracies).mean().item()
