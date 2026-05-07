import torch
from loss import DSILossProcessor
from functions import gradient_penalty, trim_image, downsample, AP


def train_DSIGAN(loader, opt, opt_G, opt_Ds, opt_Dsp, G, Ds, Dsp, epoch, params):
    G.train()
    Ds.train()
    Dsp.train()
    loss_engine = DSILossProcessor(gamma=params['gamma'], delta=params['delta'])

    for i, batch in enumerate(loader):
        in_pan, _, in_lr, in_lru, _, _, in_pan_l = [b.cuda() if opt.cuda else b for b in batch]

        for _ in range(params.get('n_critic', 1)):
            with torch.no_grad():
                fake = trim_image(G(in_pan, in_lru, in_lr))

            d_spec_real = Ds(in_lr)
            d_spec_fake = Ds(downsample(fake))
            gp_spec = gradient_penalty(opt.cuda, Ds, in_lr, downsample(fake))
            l_ds = -torch.mean(d_spec_real) + torch.mean(d_spec_fake) + 10.0 * gp_spec

            opt_Ds.zero_grad()
            l_ds.backward()
            opt_Ds.step()

            d_spat_real = Dsp(in_pan)
            d_spat_fake = Dsp(AP(fake))
            gp_spat = gradient_penalty(opt.cuda, Dsp, in_pan, AP(fake))
            l_dsp = -torch.mean(d_spat_real) + torch.mean(d_spat_fake) + 10.0 * gp_spat

            opt_Dsp.zero_grad()
            l_dsp.backward()
            opt_Dsp.step()

        fake = trim_image(G(in_pan, in_lru, in_lr))

        l_adv = params['alpha'] * (-torch.mean(Ds(downsample(fake)))) + \
                params['beta'] * (-torch.mean(Dsp(AP(fake))))

        l_qss, qnr = loss_engine(fake, in_lr, in_pan, in_pan_l)
        l_total_g = l_adv + l_qss

        opt_G.zero_grad();
        l_total_g.backward();
        opt_G.step()

        if i % 20 == 0:
            print(f"E[{epoch}] I[{i}] G:{l_total_g.item():.4f} QNR:{qnr.item():.4f}")