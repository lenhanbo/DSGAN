import torch
from torch import nn
from torch.nn import functional as F

from networks.BigGAN_layers import SNConv2d


class SnakeConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=5,
        sn_kwargs=None
    ):

        super().__init__()

        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and >= 3")

        if out_channels % 2:
            raise ValueError("out_channels must be even")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.radius = kernel_size // 2

        self.offset_head = nn.Conv2d(
            in_channels,
            4 * self.radius,
            kernel_size=3,
            padding=1
        )

        projection = nn.Conv2d if sn_kwargs is None else SNConv2d
        kwargs = {} if sn_kwargs is None else sn_kwargs

        self.horizontal = projection(
            in_channels * kernel_size,
            out_channels // 2,
            kernel_size=1,
            **kwargs
        )

        self.vertical = projection(
            in_channels * kernel_size,
            out_channels // 2,
            kernel_size=1,
            **kwargs
        )

        self.reset_offsets()

    def reset_offsets(self):
        if self.offset_head is not None:
            nn.init.zeros_(self.offset_head.weight)
            nn.init.zeros_(self.offset_head.bias)

    def _accumulate_steps(self, negative_side, positive_side):
        negative = negative_side.cumsum(dim=1).flip(dims=[1])
        positive = positive_side.cumsum(dim=1)
        center = torch.zeros_like(negative[:, :1])

        return torch.cat((negative, center, positive), dim=1)

    def _sample(self, features, sample_x, sample_y):
        batch, channels, height, width = features.shape
        taps = 2 * self.radius + 1

        grid_x = (2 * sample_x + 1) / width - 1
        grid_y = (2 * sample_y + 1) / height - 1

        grid = torch.stack((grid_x, grid_y), dim=-1)
        grid = grid.reshape(batch, taps * height, width, 2)

        sampled = F.grid_sample(
            features,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

        return sampled.reshape(
            batch, channels * taps, height, width
        )

    def forward(self, features):
        batch, _, height, width = features.shape

        if self.offset_head is None:
            steps = features.new_zeros(
                batch, 4 * self.radius, height, width
            )
        else:
            steps = self.offset_head(features).tanh()

        left, right, up, down = steps.chunk(4, dim=1)

        dy = self._accumulate_steps(left, right)
        dx = self._accumulate_steps(up, down)

        options = {
            "device": features.device,
            "dtype": features.dtype
        }

        x = torch.arange(width, **options).view(1, 1, 1, width)
        y = torch.arange(height, **options).view(1, 1, height, 1)

        taps = torch.arange(
            -self.radius, self.radius + 1, **options
        ).view(1, -1, 1, 1)

        horizontal = self._sample(
            features,
            (x + taps).expand_as(dy),
            y + dy
        )

        vertical = self._sample(
            features,
            x + dx,
            (y + taps).expand_as(dx)
        )

        return torch.cat(
            (
                self.horizontal(horizontal),
                self.vertical(vertical)
            ),
            dim=1
        )