import torch
import torch.nn.functional as F
import torch.nn as nn


class DSILossProcessor(nn.Module):

    def __init__(self, gamma=0.1, delta=0.1):
        super().__init__()
        self.gamma = gamma
        self.delta = delta
        self.eps = 1e-8

    def _calculate_q_index(self, a, b):
        E_a = torch.mean(a, dim=(1, 2), keepdim=True)
        E_b = torch.mean(b, dim=(1, 2), keepdim=True)
        E_a2 = torch.mean(a * a, dim=(1, 2), keepdim=True)
        E_b2 = torch.mean(b * b, dim=(1, 2), keepdim=True)
        E_ab = torch.mean(a * b, dim=(1, 2), keepdim=True)

        var_a = E_a2 - E_a ** 2
        var_b = E_b2 - E_b ** 2
        cov_ab = E_ab - E_a * E_b

        num = 4 * cov_ab * E_a * E_b
        den = (var_a + var_b + self.eps) * (E_a ** 2 + E_b ** 2 + self.eps)
        return (num / (den + self.eps)).view(-1)

    def compute_spectral_dist(self, ps, l_ms):
        c = ps.shape[1]
        dist = 0
        pairs = 0
        for i in range(c):
            for j in range(c):
                if i != j:
                    q1 = self._calculate_q_index(ps[:, i], ps[:, j])
                    q2 = self._calculate_q_index(l_ms[:, i], l_ms[:, j])
                    dist += torch.mean(torch.abs(q1 - q2))
                    pairs += 1
        return dist / pairs

    def compute_spatial_dist(self, ps, l_ms, pan, l_pan):
        c = ps.shape[1]
        dist = 0
        for i in range(c):
            q1 = self._calculate_q_index(ps[:, i], pan[:, 0])
            q2 = self._calculate_q_index(l_ms[:, i], l_pan[:, 0])
            dist += torch.mean(torch.abs(q1 - q2))
        return dist / c

    def get_edge_loss(self, x, target_edge_val):
        c = x.shape[1]
        kernel = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
                              dtype=torch.float32, device=x.device)
        kernel = kernel.view(1, 1, 3, 3).repeat(c, 1, 1, 1)
        current_edge = F.conv2d(x, kernel, padding=1, groups=c).abs().mean()
        return (current_edge - target_edge_val).abs()

    def forward(self, i_fake, input_lr, input_pan, input_pan_l):
        d_lambda = self.compute_spectral_dist(i_fake, input_lr)
        d_s = self.compute_spatial_dist(i_fake, input_lr, input_pan, input_pan_l)

        w_l = d_lambda / (d_lambda + d_s + self.eps)
        w_s = d_s / (d_lambda + d_s + self.eps)

        QNR_val = torch.clamp(1 - d_lambda, 1e-6).pow(w_l) * torch.clamp(1 - d_s, 1e-6).pow(w_s)
        l_qnr = 1.0 - QNR_val

        l_style = F.l1_loss(i_fake.mean(dim=[2, 3]), input_lr.mean(dim=[2, 3]))

        with torch.no_grad():
            c_pan = input_pan.shape[1]
            k_pan = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
                                 dtype=torch.float32, device=input_pan.device).view(1, 1, 3, 3).repeat(c_pan, 1, 1, 1)
            target_edge = F.conv2d(input_pan, k_pan, padding=1, groups=c_pan).abs().mean()

        l_struct = self.get_edge_loss(i_fake, target_edge)

        total_loss = l_qnr + self.gamma * l_struct + self.delta * l_style
        return total_loss, QNR_val