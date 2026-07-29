"""
Baseline DeepESD-style CNN for statistical downscaling (pure PyTorch).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DeepESD(nn.Module):
    """
    Simple convolutional downscaling model.

    Parameters
    ----------
    n_predictors : int
        Number of input predictor channels.
    n_outputs : int
        Number of output grid points (lat * lon).
    hidden_filters : tuple[int, int, int], optional
        Convolution layer output channels.
    """

    def __init__(
        self,
        n_predictors: int,
        n_outputs: int,
        hidden_filters: tuple[int, int, int] = (50, 25, 1),
    ) -> None:
        super().__init__()
        f1, f2, f3 = hidden_filters
        self.conv_1 = nn.Conv2d(n_predictors, f1, kernel_size=3, padding=1)
        self.conv_2 = nn.Conv2d(f1, f2, kernel_size=3, padding=1)
        self.conv_3 = nn.Conv2d(f2, f3, kernel_size=3, padding=1)
        self.out = nn.Linear(16 * 16 * f3, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv_1(x))
        x = torch.relu(self.conv_2(x))
        x = torch.relu(self.conv_3(x))
        x = torch.flatten(x, start_dim=1)
        return self.out(x)


class DeepESDOrogUpsample(nn.Module):
    """
    Experimental variant of DeepESD that injects full-resolution orography
    at the output resolution, instead of coarsening it to match the
    16x16 input grid.

    Rationale: `DeepESD` flattens 16x16 conv features straight to a dense
    layer producing the 128x128 output, with no real upsampling path, and
    any orography channel added to its input must first be coarsened down
    to 16x16 -- discarding the fine terrain detail that likely matters most
    for orographic precipitation. This variant instead:

      1. Runs the same 3-layer conv stack on the 16x16 atmospheric
         predictors (unchanged from DeepESD).
      2. Upsamples the resulting 16x16 feature map to 128x128 using
         bilinear interpolation (`nn.Upsample`) -- a fixed, non-learned
         resize, not a proper learned deconvolution, but a low-risk way to
         get a full-resolution feature map without changing the input
         pipeline.
      3. Concatenates full-resolution orography (128x128, not coarsened) as
         an extra channel at this stage.
      4. Applies a small conv head to produce the final 128x128 output
         directly as a spatial map, rather than a flattened dense layer.

    This class is intentionally separate from `DeepESD` so it does not
    disturb any existing trained checkpoints or submissions -- it is an
    independent experiment for evaluating whether full-resolution orography
    injection is worth its added complexity, pending a shared team decision
    on the final upsampling architecture.

    Parameters
    ----------
    n_predictors : int
        Number of time-varying input predictor channels (atmospheric
        variables only -- do NOT include a coarsened orography channel
        here; full-resolution orography is injected separately inside the
        model, see `forward`).
    hidden_filters : tuple[int, int, int], optional
        Convolution layer output channels for the 16x16 feature-extraction
        stage (same role as in `DeepESD`).
    head_filters : int, optional
        Output channels of the intermediate conv layer in the 128x128 head,
        before the final 1-channel output conv.
    """

    def __init__(
        self,
        n_predictors: int,
        hidden_filters: tuple[int, int, int] = (50, 25, 1),
        head_filters: int = 16,
    ) -> None:
        super().__init__()
        f1, f2, f3 = hidden_filters
        self.conv_1 = nn.Conv2d(n_predictors, f1, kernel_size=3, padding=1)
        self.conv_2 = nn.Conv2d(f1, f2, kernel_size=3, padding=1)
        self.conv_3 = nn.Conv2d(f2, f3, kernel_size=3, padding=1)

        self.upsample = nn.Upsample(size=(128, 128), mode="bilinear", align_corners=False)

        # +1 input channel for the full-resolution orography field
        # concatenated after upsampling.
        self.head_conv_1 = nn.Conv2d(f3 + 1, head_filters, kernel_size=3, padding=1)
        self.head_conv_2 = nn.Conv2d(head_filters, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, orog_hires: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, n_predictors, 16, 16) -- standardized atmospheric
            predictors, same as DeepESD's input (no orography channel).
        orog_hires : torch.Tensor
            Shape (batch, 1, 128, 128) -- full-resolution orography, one
            static field broadcast to every sample in the batch. Should be
            standardized the same way as the other channels for numeric
            stability (see `train.py`'s handling of this model variant).

        Returns
        -------
        torch.Tensor
            Shape (batch, 128, 128) -- predicted precipitation field.
        """
        features = torch.relu(self.conv_1(x))
        features = torch.relu(self.conv_2(features))
        features = torch.relu(self.conv_3(features))  # (batch, f3, 16, 16)

        features = self.upsample(features)  # (batch, f3, 128, 128)
        combined = torch.cat([features, orog_hires], dim=1)  # (batch, f3+1, 128, 128)

        out = torch.relu(self.head_conv_1(combined))
        out = self.head_conv_2(out)  # (batch, 1, 128, 128)
        return out.squeeze(1)  # (batch, 128, 128)


class DeepESDLearnedUpsample(nn.Module):
    """
    DeepESD variant with a real, learned upsampling path instead of the
    baseline's flatten-to-dense layer.

    Background: the original `DeepESD` runs 3 conv layers at 16x16, then
    flattens straight to a dense layer producing the 128x128 output --
    there is no real upsampling path, just a giant fully-connected layer
    doing all the work of "inventing" the extra resolution.

    A prior experiment (`DeepESDOrogUpsample`) tried a *fixed* upsample
    (`nn.Upsample`, bilinear interpolation -- no learnable parameters) and
    found it performed substantially worse than the baseline (val loss
    ~75 vs. ~51). The likely reason: a fixed resize can only stretch
    existing values smoothly, it cannot learn to reconstruct detail.

    This class instead uses a stack of `nn.ConvTranspose2d` layers, which
    *do* have learnable weights, to upsample in stages: 16x16 -> 32x32 ->
    64x64 -> 128x128, with a regular conv after each doubling to let the
    network refine the enlarged features before the next stage. This is
    standard practice in image super-resolution / segmentation
    architectures and is expected to substantially outperform both the
    original flatten-to-dense baseline and the fixed-bilinear-upsample
    experiment.

    Orography, if desired, should be included the same way as in the
    original `DeepESD` pipeline: as one more channel in `n_predictors`,
    already coarsened to 16x16 by `train.py`'s `load_static_orography`
    (see `train.py`). No special handling is needed here, since this class
    takes the same flat "predictor channels in, spatial map out" contract
    as `DeepESD` -- only the internal architecture differs.

    Parameters
    ----------
    n_predictors : int
        Number of input predictor channels (atmospheric variables, plus
        orography if included as an extra channel -- e.g. 16 total if
        using the 15 atmospheric variables + 1 coarsened orography field).
    feature_filters : tuple[int, int, int], optional
        Convolution layer output channels for the 16x16 feature-extraction
        stage (same role as `hidden_filters` in `DeepESD`).
    upsample_filters : tuple[int, int, int], optional
        Output channels after each of the three upsampling stages
        (16x16->32x32, 32x32->64x64, 64x64->128x128 respectively).
    """

    def __init__(
        self,
        n_predictors: int,
        feature_filters: tuple[int, int, int] = (50, 25, 16),
        upsample_filters: tuple[int, int, int] = (32, 16, 8),
    ) -> None:
        super().__init__()
        f1, f2, f3 = feature_filters
        u1, u2, u3 = upsample_filters

        # Feature extraction at native 16x16 resolution (same role as
        # DeepESD's conv stack, but keeps more channels going into the
        # upsampling path instead of collapsing to a single channel).
        self.conv_1 = nn.Conv2d(n_predictors, f1, kernel_size=3, padding=1)
        self.conv_2 = nn.Conv2d(f1, f2, kernel_size=3, padding=1)
        self.conv_3 = nn.Conv2d(f2, f3, kernel_size=3, padding=1)

        # Stage 1: 16x16 -> 32x32
        self.up_1 = nn.ConvTranspose2d(f3, u1, kernel_size=4, stride=2, padding=1)
        self.refine_1 = nn.Conv2d(u1, u1, kernel_size=3, padding=1)

        # Stage 2: 32x32 -> 64x64
        self.up_2 = nn.ConvTranspose2d(u1, u2, kernel_size=4, stride=2, padding=1)
        self.refine_2 = nn.Conv2d(u2, u2, kernel_size=3, padding=1)

        # Stage 3: 64x64 -> 128x128
        self.up_3 = nn.ConvTranspose2d(u2, u3, kernel_size=4, stride=2, padding=1)
        self.refine_3 = nn.Conv2d(u3, u3, kernel_size=3, padding=1)

        # Final 1-channel output conv, producing the precipitation map.
        self.out_conv = nn.Conv2d(u3, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, n_predictors, 16, 16) -- standardized predictors
            (atmospheric variables, optionally including a coarsened
            orography channel -- same input contract as DeepESD).

        Returns
        -------
        torch.Tensor
            Shape (batch, 128, 128) -- predicted precipitation field.
        """
        x = torch.relu(self.conv_1(x))
        x = torch.relu(self.conv_2(x))
        x = torch.relu(self.conv_3(x))  # (batch, f3, 16, 16)

        x = torch.relu(self.up_1(x))  # (batch, u1, 32, 32)
        x = torch.relu(self.refine_1(x))

        x = torch.relu(self.up_2(x))  # (batch, u2, 64, 64)
        x = torch.relu(self.refine_2(x))

        x = torch.relu(self.up_3(x))  # (batch, u3, 128, 128)
        x = torch.relu(self.refine_3(x))

        out = self.out_conv(x)  # (batch, 1, 128, 128)
        return out.squeeze(1)  # (batch, 128, 128)
