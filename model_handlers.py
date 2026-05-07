import torch
import torch.optim as optim
import models, train
import os
from functions import trim_image

class DSIGAN_Handler:
    def __init__(self, opt, loaders):
        self.opt = opt
        self.train_loader = loaders['train']
        self.test_loader = loaders['test']

        self.G = models.DSIGAN_Generator(res_layers=3, high_pass=True)
        self.D_spectral = models.DSIGAN_PatchDiscriminator(in_c=4)
        self.D_spatial = models.DSIGAN_PatchDiscriminator(in_c=1)

        self.components = ['G', 'D_spectral', 'D_spatial']
        self._setup_device()

    def _setup_device(self):
        if self.opt.cuda:
            for c in self.components:
                setattr(self, c, getattr(self, c).cuda())

    def configure_optimizers(self):
        self.opt_G = optim.Adam(self.G.parameters(), lr=self.opt.lr, betas=(0.5, 0.999))
        self.opt_D_spec = optim.Adam(self.D_spectral.parameters(), lr=self.opt.lr)
        self.opt_D_spat = optim.Adam(self.D_spatial.parameters(), lr=self.opt.lr)

        self.schedulers = [optim.lr_scheduler.StepLR(getattr(self, f'opt_{n}'), 100, 0.9)
                           for n in ['G', 'D_spec', 'D_spat']]

    def execute_training(self):
        self.configure_optimizers()
        for epoch in range(self.opt.start_epoch, self.opt.epochs + 1):
            metrics = train.train_DSIGAN(
                self.train_loader, self.opt,
                self.opt_G, self.opt_D_spec, self.opt_D_spat,
                self.G, self.D_spectral, self.D_spatial,
                epoch, params={'alpha': 5e-4, 'beta': 2e-4, 'lambda': 1, 'gamma': 1, 'delta': 1}
            )
            for s in self.schedulers: s.step()
            if epoch % self.opt.save_freq == 0: self.save(epoch)

    def save(self, epoch):
        save_dir = os.path.join(self.opt.outpath, "checkpoints")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
            print(f"Created directory: {save_dir}")
        save_path = os.path.join(save_dir, f"dsigan_epoch_{epoch}.pth")
        state = {f'net_{c}': getattr(self, c).state_dict() for c in self.components}
        torch.save(state, save_path)
        print(f"Successfully saved checkpoint to: {save_path}")

    def test(self, suffix=""):
        self.G.eval()
        save_dir = os.path.join(self.opt.outpath, f"model_out{suffix}")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        print(f"===> Saving test results to: {save_dir}")

        with torch.no_grad():
            for i, batch in enumerate(self.test_loader):
                in_pan, _, in_lr, in_lru, _, filenames, _ = [
                    b.cuda() if self.opt.cuda and isinstance(b, torch.Tensor) else b
                    for b in batch
                ]
                output = self.G(in_pan, in_lru, in_lr)
                output = trim_image(output)
                for j in range(output.size(0)):
                    idx = filenames[j].item() if torch.is_tensor(filenames[j]) else filenames[j]
                    save_path = os.path.join(save_dir, f"{idx:04d}_result.pth")
                    torch.save(output[j].cpu(), save_path)
        print(f"===> Finished testing {len(self.test_loader)} batches.")