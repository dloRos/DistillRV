"""Residual gait encoders, local patch attention and centroid-based scores."""

from copy import deepcopy

from torch import Tensor, nn


def _initialize_convolution(layer: nn.Module) -> None:
    if isinstance(layer, nn.Conv2d):
        nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")


class ResidualBlock(nn.Module):
    """Two convolutions with a projection when the resolution changes."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.apply(_initialize_convolution)

    def forward(self, images: Tensor) -> Tensor:
        features = self.relu(self.norm1(self.conv1(images)))
        features = self.norm2(self.conv2(features))
        return self.relu(features + self.shortcut(images))


class PatchAttention(nn.Module):
    """Apply self-attention across the six local embeddings of each recording."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(channels, num_heads=8, dropout=0.1)
        self.norm = nn.LayerNorm(channels)
        self.projection = nn.Linear(channels, channels)
        nn.init.xavier_uniform_(self.attention.out_proj.weight)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, tokens: Tensor) -> Tensor:
        # Sequence axis: patches. Batch axis: separate recordings.
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return self.projection(self.norm(attended))


class GaitEncoder(nn.Module):
    """Map a batch of RGB gait images to 512-dimensional embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.stem.apply(_initialize_convolution)
        self.stages = nn.Sequential(
            ResidualBlock(64, 64, stride=1),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 512, stride=2),
        )

    def forward(self, images: Tensor) -> Tensor:
        features = self.stages(self.stem(images))
        return features.mean(dim=(-2, -1))


def build_encoders() -> nn.ModuleDict:
    """Initialize separate global, local and attention modules for each modality."""
    encoders = nn.ModuleDict()
    for modality in ("radar", "silhouette"):
        encoders[modality] = GaitEncoder()
        encoders[f"{modality}_local"] = deepcopy(encoders[modality])
        encoders[f"{modality}_attention"] = PatchAttention(512)
    return encoders


def prototype_logits(support: Tensor, query: Tensor) -> Tensor:
    """Score each query against the mean embedding of each support class.

    Support has shape (classes, shots, features). Query may have any leading
    dimensions. Each logit is the negative squared distance to a class mean.
    """
    prototypes = support.mean(dim=1)
    return -(query.unsqueeze(-2) - prototypes).square().sum(dim=-1)
