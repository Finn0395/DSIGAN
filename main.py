import argparse
import os
import torch
from torch.utils.data import DataLoader
from model_handlers import DSIGAN_Handler
from dataset import DataProcessor

def main():
    parser = argparse.ArgumentParser(description='DSIGAN Training and Testing Entry')

    parser.add_argument('--dataset_name', type=str, default='ZY-3')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--outpath', type=str, required=True)

    parser.add_argument('--test_only', action='store_true')
    parser.add_argument('--checkpoint', type=str, default=None)

    parser.add_argument('--start_epoch', type=int, default=1)
    parser.add_argument('--save_freq', type=int, default=1)
    parser.add_argument('--test_freq', type=int, default=1)
    parser.add_argument('--decay_step', type=int, default=100)

    opt = parser.parse_args()

    mode_dir = "test" if opt.test_only else "train"
    data_dir = [os.path.join("./data", opt.dataset_name, mode_dir)]

    if not os.path.exists(data_dir[0]):
        os.makedirs(data_dir[0], exist_ok=True)

    dataset = DataProcessor(data_dir)
    loader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=(not opt.test_only))

    loaders = {'train': loader, 'test': loader}

    handler = DSIGAN_Handler(opt, loaders)

    if opt.checkpoint:
        print(f"===> Loading checkpoint: {opt.checkpoint}")
        checkpoint = torch.load(opt.checkpoint, weights_only=True)
        handler.G.load_state_dict(checkpoint['net_G'])
        if 'net_D1' in checkpoint: handler.D1.load_state_dict(checkpoint['net_D1'])
        if 'net_D2' in checkpoint: handler.D2.load_state_dict(checkpoint['net_D2'])

    if opt.test_only:
        print("===> Running Inference Mode...")
        handler.test("_final_eval")
    else:
        print("===> Running Training Mode...")
        handler.execute_training()


if __name__ == "__main__":
    main()