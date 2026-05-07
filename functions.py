import torch
import torch.autograd as autograd
import torch.nn.functional as F
import torch.nn as nn


def AP(img):
    return torch.mean(img, dim=1, keepdim=True)


def get_edge(data):
    rs = F.avg_pool2d(data, kernel_size=5, stride=1, padding=2)
    return data - rs


def trim_image(image, L=0, R=2048):
    device = image.device
    L = torch.tensor([L], dtype=torch.float32, device=device)
    R = torch.tensor([R], dtype=torch.float32, device=device)
    return torch.min(torch.max(image, L), R)


def gradient_penalty(use_cuda, D, real_samples, fake_samples):
    device = real_samples.device
    alpha = torch.rand((real_samples.size(0), 1, 1, 1), device=device)

    interpolates = (alpha * real_samples + ((1 - alpha) * fake_samples)).requires_grad_(True)
    d_interpolates = D(interpolates)

    fake = torch.ones(d_interpolates.size(), device=device, requires_grad=False)

    gradients = autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    return ((gradients.norm(2, dim=1) - 1) ** 2).mean()


def dsi_weight_init(m):
    classname = m.__class__.__name__
    if 'Conv' in classname:
        if hasattr(m, 'weight') and m.weight is not None:
            nn.init.xavier_normal_(m.weight.data)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.data.zero_()
    elif 'BatchNorm' in classname:
        if hasattr(m, 'weight') and m.weight is not None:
            m.weight.data.fill_(1)
        if hasattr(m, 'bias') and m.bias is not None:
            m.bias.data.zero_()


def downsample(imgs, r=4, mode='bicubic'):
    h, w = imgs.shape[2:]
    return F.interpolate(imgs, size=[h // r, w // r], mode=mode, align_corners=True)


def upsample(imgs, r=4, mode='bicubic'):
    h, w = imgs.shape[2:]
    return F.interpolate(imgs, size=[h * r, w * r], mode=mode, align_corners=True)