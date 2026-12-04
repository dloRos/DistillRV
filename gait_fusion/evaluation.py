"""Enroll support captures and identify held-out queries by nearest centroid."""

from typing import Optional

import torch
from torch import Tensor, nn

from .data import Episode, EpisodeSampler
from .models import GaitEncoder, prototype_logits


@torch.no_grad()
def _embed(encoder: GaitEncoder, images: Tensor) -> Tensor:
    device = next(encoder.parameters()).device
    batches = images.flatten(0, 1).split(32)
    features = torch.cat([encoder(batch.to(device)).cpu() for batch in batches])
    return features.reshape(*images.shape[:2], -1)


@torch.no_grad()
def enroll(encoders: nn.ModuleDict, sampler: EpisodeSampler) -> dict[str, Tensor]:
    """Compute the final fused centroids from the fixed target training support."""
    encoders.eval()
    centroids = {}
    for identity, radar, silhouette in sampler.enrollment_batches():
        radar = _embed(encoders["radar"], radar[: sampler.shots].unsqueeze(0))
        silhouette = _embed(encoders["silhouette"], silhouette[: sampler.shots].unsqueeze(0))
        centroids[identity] = ((radar + silhouette) * 0.5).mean(dim=1).squeeze(0)
    return centroids


def evaluate_episode(
    radar_encoder: GaitEncoder,
    silhouette_encoder: GaitEncoder,
    episode: Episode,
    classifier: str = "centroid",
    *,
    centroids: Optional[dict[str, Tensor]] = None,
) -> float:
    """Predict against the entire enrollment and use query labels only for scoring."""
    if classifier != "centroid":
        raise ValueError("Use the nearest-centroid classifier.")
    start = episode.shots if centroids else 0
    radar = _embed(radar_encoder.eval(), episode.radar[:, start:])
    silhouette = _embed(silhouette_encoder.eval(), episode.silhouette[:, start:])
    features = (radar + silhouette) * 0.5
    if centroids:
        missing = set(episode.identities).difference(centroids)
        if missing or len(episode.identities) != features.size(0):
            raise ValueError(f"Each query class needs an enrolled identity. Missing: {sorted(missing)}.")
        enrolled = sorted(centroids)
        class_index = {name: index for index, name in enumerate(enrolled)}
        support = torch.stack([centroids[name] for name in enrolled]).unsqueeze(1)
        query = features
        labels = torch.tensor([class_index[name] for name in episode.identities])
    else:
        if episode.shots == 0:
            raise ValueError("A source checkpoint needs labeled enrollment images. Set --shots.")
        support, query = features[:, : episode.shots], features[:, episode.shots :]
        labels = torch.arange(features.size(0))
    predicted = prototype_logits(support, query).argmax(dim=-1)
    return predicted.eq(labels[:, None]).float().mean().item()
