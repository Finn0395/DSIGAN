import torch
import torch.nn as nn
import torch.nn.functional as F
from cbam import CBAM
from SE import SEAttention
from functions import get_edge

class DSI_CoreBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)
        self.pw = nn.Conv2d(channels, channels, 1)
        self.act = nn.GELU()
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        return x + self.norm(self.pw(self.act(self.dw(x))))


class DSIGAN_Generator(nn.Module):
    def __init__(self, res_layers=3, high_pass=True):
        super().__init__()
        self.hp = high_pass

        self.style_enc = nn.Sequential(
            nn.Conv2d(4, 32, 7, 1, 3), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, 1, 1), SEAttention(128)
        )
        self.style_gap = nn.AdaptiveAvgPool2d(1)
        self.style_fc = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128 * 8 * 8)
        )

        self.struct_enc = nn.Sequential(
            nn.Conv2d(1, 32, 7, 2, 3), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1, groups=32), nn.Conv2d(64, 64, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, 1, 1, groups=64), nn.Conv2d(128, 128, 1),
            CBAM(128)
        )

        self.decoder = nn.Sequential(
            *[DSI_CoreBlock(128) for _ in range(res_layers)],
            nn.ConvTranspose2d(128, 64, 2, 2), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 2, 2), nn.ReLU(),
            nn.Conv2d(32, 4, 7, 1, 3)
        )

    def forward(self, pan, lr_u, lr):
        p_in, l_in = (get_edge(pan), get_edge(lr)) if self.hp else (pan, lr)

        s_feat = self.style_enc(l_in)
        s_vec = self.style_gap(s_feat).view(s_feat.size(0), -1)
        s_map = self.style_fc(s_vec).view(-1, 128, 8, 8)

        st_feat = self.struct_enc(p_in)
        s_map_resized = F.interpolate(s_map, size=st_feat.shape[-2:], mode='bilinear')

        fused = F.instance_norm(st_feat) * s_map_resized

        out = self.decoder(fused)
        return out + lr_u if self.hp else out

class DSIGAN_PatchDiscriminator(nn.Module):
    def __init__(self, in_c=4):
        super().__init__()

        def d_block(in_f, out_f, stride=2):
            return nn.Sequential(nn.Conv2d(in_f, out_f, 4, stride, 1), nn.LeakyReLU(0.2, True))

        self.model = nn.Sequential(
            d_block(in_c, 64), d_block(64, 128), d_block(128, 256, 1),
            nn.Conv2d(256, 1, 4, 1, 1)
        )

    def forward(self, x): return self.model(x)