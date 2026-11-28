"""2D Swin-UNet: timm Swin-T encoder + U-Net decoder, optional bottleneck fusion."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class _Conv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class _Up(nn.Module):
    def __init__(self, cin, skip, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.conv = nn.Sequential(_Conv(cout + skip, cout), _Conv(cout, cout))

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class SwinUnet(nn.Module):
    """Swin-T (ImageNet via timm) + skip decoder. extra_ch=0 is Run 1 (no handcrafted branch)."""

    def __init__(self, num_classes=9, extra_ch=0, pretrained=True):
        super().__init__()
        self.extra_ch = extra_ch
        self.encoder = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            features_only=True,
            in_chans=3,
        )
        chs = [96, 192, 384, 768]
        if extra_ch:
            self.extra_proj = nn.Sequential(nn.Conv2d(extra_ch, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
            self.fuse = nn.Sequential(nn.Conv2d(chs[-1] + 64, chs[-1], 1, bias=False), nn.BatchNorm2d(chs[-1]), nn.ReLU(inplace=True))
        self.up3 = _Up(chs[3], chs[2], chs[2])
        self.up2 = _Up(chs[2], chs[1], chs[1])
        self.up1 = _Up(chs[1], chs[0], chs[0])
        self.head = nn.Sequential(
            nn.ConvTranspose2d(chs[0], 48, 2, stride=2),
            _Conv(48, 48),
            nn.ConvTranspose2d(48, 24, 2, stride=2),
            _Conv(24, 24),
            nn.Conv2d(24, num_classes, 1),
        )

    def forward(self, x, extra=None):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        feats = [f.permute(0, 3, 1, 2).contiguous() for f in self.encoder(x)]
        b = feats[-1]
        if self.extra_ch:
            if extra is None:
                extra = x.new_zeros(x.size(0), self.extra_ch, x.size(2), x.size(3))
            extra = F.interpolate(extra, size=b.shape[-2:], mode="bilinear", align_corners=False)
            b = self.fuse(torch.cat([b, self.extra_proj(extra)], dim=1))
        x = self.up3(b, feats[2])
        x = self.up2(x, feats[1])
        x = self.up1(x, feats[0])
        return self.head(x)
