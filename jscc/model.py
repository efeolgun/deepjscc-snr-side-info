"""DeepJSCC (Bourtsoulatze et al., 2019) with optional ADJSCC attention modules (Xu et al., 2022).

Channel symbols are real tensors: the 2k real encoder outputs are read as k complex symbols.
"""
import math

import torch
import torch.nn as nn


class PowerNormalization(nn.Module):
    """Scale the latent so that the complex symbols have average power P.

    tile=None: one constraint per image. tile=t: one constraint per t x t block of the latent map.
    """

    def __init__(self, P=1.0):
        super().__init__()
        self.P = P

    def forward(self, z, tile=None):
        B, C, H, W = z.shape
        if tile is None:
            energy = z.pow(2).flatten(1).sum(1).view(B, 1, 1, 1)
            k = C * H * W / 2
            return z * torch.sqrt(k * self.P / (energy + 1e-8))
        if H % tile or W % tile:
            raise ValueError(f"latent {H}x{W} is not divisible by tile {tile}")
        zt = z.view(B, C, H // tile, tile, W // tile, tile)
        energy = zt.pow(2).sum(dim=(1, 3, 5), keepdim=True)
        k = C * tile * tile / 2
        return (zt * torch.sqrt(k * self.P / (energy + 1e-8))).view(B, C, H, W)


class Channel(nn.Module):
    """y = h x + n for k complex symbols stored as [B, 2k] reals.

    sigma^2 = P / 10^(SNR/10) per complex symbol. kind: "awgn" or "rayleigh" (one h ~ CN(0, 1)
    per image, unknown to the decoder).
    """

    def __init__(self, kind="awgn", P=1.0):
        super().__init__()
        if kind not in ("awgn", "rayleigh"):
            raise ValueError(f"unknown channel: {kind}")
        self.kind = kind
        self.P = P

    def draw_h(self, batch, device):
        return torch.randn(batch, 1, 2, device=device) / math.sqrt(2)

    def forward(self, x, snr_db, h=None, noise=None):
        """noise: optional standard normal tensor shaped like x, so that tests can pair draws."""
        B = x.size(0)
        x = x.view(B, -1, 2)
        noise_var = self.P / (10 ** (snr_db / 10))
        if noise is None:
            noise = torch.randn_like(x)
        noise = noise.view_as(x) * torch.sqrt(noise_var / 2).unsqueeze(-1)
        if self.kind == "awgn":
            return (x + noise).flatten(1)
        hr, hi = h[..., 0], h[..., 1]
        xr, xi = x[..., 0], x[..., 1]
        return (torch.stack([hr * xr - hi * xi, hr * xi + hi * xr], dim=-1) + noise).flatten(1)


class AttentionFeature(nn.Module):
    """[mean of each feature map, SNR] -> FC -> ReLU -> FC -> sigmoid -> one factor per map."""

    def __init__(self, channels, hidden=16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels + 1, hidden), nn.ReLU(),
            nn.Linear(hidden, channels), nn.Sigmoid(),
        )
        self.last_factors = None

    def forward(self, f, snr_db):
        factors = self.mlp(torch.cat([f.mean(dim=(2, 3)), snr_db], dim=1))
        self.last_factors = factors.detach()
        return f * factors[:, :, None, None]


def conv(cin, cout, stride):
    return nn.Conv2d(cin, cout, 5, stride=stride, padding=2)


def deconv(cin, cout, stride):
    return nn.ConvTranspose2d(cin, cout, 5, stride=stride, padding=2, output_padding=stride - 1)


class Encoder(nn.Module):
    """Five 5x5 conv layers (16, 32, 32, 32, c filters), PReLU, the first two with stride 2."""

    def __init__(self, c, attention=False):
        super().__init__()
        widths = [3, 16, 32, 32, 32, c]
        strides = [2, 2, 1, 1, 1]
        self.convs = nn.ModuleList(conv(widths[i], widths[i + 1], strides[i]) for i in range(5))
        self.acts = nn.ModuleList(nn.PReLU() for _ in range(5))
        self.afs = nn.ModuleList(AttentionFeature(widths[i + 1]) for i in range(4)) if attention else None

    def forward(self, x, snr_db):
        for i in range(5):
            x = self.acts[i](self.convs[i](x))
            if self.afs is not None and i < 4:
                x = self.afs[i](x, snr_db)
        return x


class Decoder(nn.Module):
    """Mirror of the encoder with transposed convolutions and a sigmoid output."""

    def __init__(self, c, attention=False):
        super().__init__()
        widths = [c, 32, 32, 32, 16, 3]
        strides = [1, 1, 1, 2, 2]
        self.convs = nn.ModuleList(deconv(widths[i], widths[i + 1], strides[i]) for i in range(5))
        self.acts = nn.ModuleList([nn.PReLU() for _ in range(4)] + [nn.Sigmoid()])
        self.afs = nn.ModuleList(AttentionFeature(widths[i + 1]) for i in range(4)) if attention else None

    def forward(self, y, snr_db):
        for i in range(5):
            y = self.acts[i](self.convs[i](y))
            if self.afs is not None and i < 4:
                y = self.afs[i](y, snr_db)
        return y


class DeepJSCC(nn.Module):
    """Encoder -> power normalization -> channel -> decoder.

    For an H x W image, k = c * H * W / 32 complex symbols, so k/n = c / 96.
    """

    def __init__(self, c=16, channel="awgn", attention=False, P=1.0):
        super().__init__()
        self.c = c
        self.attention = attention
        self.encoder = Encoder(c, attention)
        self.norm = PowerNormalization(P)
        self.channel = Channel(channel, P)
        self.decoder = Decoder(c, attention)

    def encode(self, x, side=None, power_tile=None):
        if self.attention and side is None:
            raise ValueError("an attention model needs the SNR side information")
        return self.norm(self.encoder(x, side), power_tile)

    def decode(self, y, side=None):
        if self.attention and side is None:
            raise ValueError("an attention model needs the SNR side information")
        return self.decoder(y, side)

    def forward(self, x, snr_db, side=None, h=None, power_tile=None, noise=None):
        """snr_db: true SNR [B, 1], used only by the channel. side: SNR given to the attention
        modules [B, 1]. h: fading coefficients [B, 1, 2] for a Rayleigh channel."""
        if self.channel.kind == "rayleigh" and h is None:
            raise ValueError("a Rayleigh channel needs h")
        z = self.encode(x, side, power_tile)
        y = self.channel(z.flatten(1), snr_db, h, noise)
        return self.decode(y.view(z.shape), side)

    def attention_factors(self):
        if not self.attention:
            return []
        return [m.last_factors for m in list(self.encoder.afs) + list(self.decoder.afs)]

