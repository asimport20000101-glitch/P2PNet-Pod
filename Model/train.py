# Based on P2PNet (Copyright (C) 2021 THL A29 Limited, a Tencent company).
# Modified by P2PNet-Pod Authors (2026): AdamW + WarmupCosineLR, CAM, RLS,
# confidence-weighted localization loss, photometric augs, and early stopping.
import argparse
import datetime
import math
import os
import random
import time
import warnings

import numpy as np
import torch
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader

from crowd_datasets import build_dataset
from engine import evaluate_crowd_no_overlap, train_one_epoch
from models import build_model, remap_legacy_state_dict
import util.misc as utils

warnings.filterwarnings('ignore')


class WarmupCosineLR(torch.optim.lr_scheduler._LRScheduler):
    """Linear warmup followed by cosine annealing."""

    def __init__(self, optimizer, warmup_epochs, total_epochs, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            alpha = (self.last_epoch + 1) / max(self.warmup_epochs, 1)
            return [base_lr * alpha for base_lr in self.base_lrs]
        progress = (self.last_epoch - self.warmup_epochs) / max(
            self.total_epochs - self.warmup_epochs, 1
        )
        cos_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return [base_lr * cos_decay for base_lr in self.base_lrs]


def get_args_parser():
    parser = argparse.ArgumentParser('Set parameters for training P2PNet', add_help=False)

    # Training hyperparameters
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=181, type=int)
    parser.add_argument('--warmup_epochs', default=10, type=int,
                        help='number of linear warmup epochs')
    parser.add_argument('--clip_max_norm', default=0.1, type=float,
                        help='gradient clipping max norm')

    # Model configuration
    parser.add_argument('--frozen_weights', type=str, default=None,
                        help='Path to pretrained weights for frozen-backbone training')
    parser.add_argument('--backbone', default='vgg16_bn', type=str,
                        help='Name of the convolutional backbone')
    parser.add_argument('--pretrained_backbone', type=str, default=None,
                        help='Optional path to custom pretrained backbone weights')
    parser.add_argument('--fpn_channels', default=256, type=int,
                        help='number of FPN output channels')
    parser.add_argument('--fpn_fusion_levels', default=2, type=int, choices=[2, 3],
                        help='FPN fusion levels: 2=(C4+C5), 3=(C3+C4+C5)')
    parser.add_argument('--region_scale', action='store_true',
                        help='Enable region-wise logit scaling on head output')

    # Matcher
    parser.add_argument('--set_cost_class', default=1, type=float,
                        help='Class coefficient in matching cost')
    parser.add_argument('--set_cost_point', default=0.05, type=float,
                        help='Point distance coefficient in matching cost')
    parser.add_argument('--context_matching', action='store_true',
                        help='Enable context-aware multi-factor Hungarian matching')
    parser.add_argument('--match_unc_phi', default=1.0, type=float,
                        help='Uncertainty weight phi in context-aware matching')
    parser.add_argument('--match_dens_gamma', default=0.1, type=float,
                        help='Density penalty weight gamma in context-aware matching')
    parser.add_argument('--match_dens_lambda', default=0.5, type=float,
                        help='Density difference decay lambda in context-aware matching')
    parser.add_argument('--match_knn_k', default=5, type=int,
                        help='Number of nearest neighbors K for local density')

    # Loss & anchors
    parser.add_argument('--point_loss_coef', default=0.0002, type=float)
    parser.add_argument('--point_loss', default='mse', type=str, choices=['mse', 'conf_weighted'],
                        help='Point loss: mse (standard) or conf_weighted (confidence-weighted MSE)')
    parser.add_argument('--eos_coef', default=0.5, type=float,
                        help='Relative classification weight of the background class')
    parser.add_argument('--row', default=2, type=int, help='row number of anchor points')
    parser.add_argument('--line', default=2, type=int, help='line number of anchor points')

    # Dataset & augmentation
    parser.add_argument('--dataset_file', default='soybean_pod')
    parser.add_argument('--data_root', default='../datasets',
                        help='path to the dataset root directory')
    parser.add_argument('--aug_hsv', action='store_true',
                        help='enable HSV shift augmentation')
    parser.add_argument('--aug_color_jitter', action='store_true',
                        help='enable color jitter augmentation')
    parser.add_argument('--aug_blur', action='store_true',
                        help='enable Gaussian blur augmentation')

    # Output directories
    parser.add_argument('--output_dir', default='./log', help='path to save logs')
    parser.add_argument('--checkpoints_dir', default='./ckpt', help='path to save checkpoints')
    parser.add_argument('--tensorboard_dir', default='./runs', help='path to save tensorboard logs')

    # Evaluation & early stopping
    parser.add_argument('--eval_start_epoch', default=24, type=int,
                        help='start evaluation from this epoch')
    parser.add_argument('--eval_freq', default=3, type=int,
                        help='evaluate every N epochs after eval_start_epoch')
    parser.add_argument('--eval_threshold', default=0.5, type=float,
                        help='confidence threshold for validation evaluation')
    parser.add_argument('--early_stop_patience', default=15, type=int,
                        help='early stop if no improvement for N consecutive evaluations')

    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--resume', default='',
                        help='checkpoint path or directory (auto-resumes latest.pth if present)')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N', help='start epoch')
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--gpu_id', default=0, type=int, help='GPU index for training')

    return parser


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model, criterion = build_model(args, training=True)
    model.to(device)
    criterion.to(device)
    model_without_ddp = model

    if args.pretrained_backbone:
        bb_ckpt = torch.load(args.pretrained_backbone, map_location='cpu', weights_only=False)
        missing, unexpected = model_without_ddp.backbone.load_state_dict(bb_ckpt, strict=False)
        print('[init] loaded pretrained backbone:', args.pretrained_backbone)
        if missing:
            print('[init] missing keys:', missing)
        if unexpected:
            print('[init] unexpected keys:', unexpected)

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)

    named_params = list(model_without_ddp.named_parameters())
    param_dicts = [
        {'params': [p for n, p in named_params if 'backbone' not in n and p.requires_grad]},
        {
            'params': [p for n, p in named_params if 'backbone' in n and p.requires_grad],
            'lr': args.lr_backbone,
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = WarmupCosineLR(
        optimizer, warmup_epochs=args.warmup_epochs, total_epochs=args.epochs
    )

    loading_data = build_dataset(args=args)
    train_set, val_set = loading_data(
        args.data_root,
        aug_hsv=args.aug_hsv,
        aug_color_jitter=args.aug_color_jitter,
        aug_blur=args.aug_blur,
    )

    sampler_train = torch.utils.data.RandomSampler(train_set)
    sampler_val = torch.utils.data.SequentialSampler(val_set)
    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True
    )

    data_loader_train = DataLoader(
        train_set,
        batch_sampler=batch_sampler_train,
        collate_fn=utils.collate_fn_crowd,
        num_workers=args.num_workers,
    )
    data_loader_val = DataLoader(
        val_set,
        1,
        sampler=sampler_val,
        drop_last=False,
        collate_fn=utils.collate_fn_crowd,
        num_workers=args.num_workers,
    )

    if args.frozen_weights is not None:
        checkpoint = torch.load(args.frozen_weights, map_location='cpu', weights_only=False)
        model_without_ddp.load_state_dict(remap_legacy_state_dict(checkpoint['model']), strict=False)

    if not args.resume:
        latest = os.path.join(args.checkpoints_dir, 'latest.pth')
        if os.path.exists(latest):
            args.resume = latest
            print(f'[auto-resume] resuming from: {latest}')
    elif os.path.isdir(args.resume):
        args.resume = os.path.join(args.resume, 'latest.pth')
        print(f'[resume] using checkpoint: {args.resume}')

    resume_state = {}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        model_without_ddp.load_state_dict(remap_legacy_state_dict(checkpoint['model']))
        if ('optimizer' in checkpoint
                and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint):
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1
            resume_state['best_mae'] = (
                float(checkpoint['best_mae']) if 'best_mae' in checkpoint else float('inf')
            )
            resume_state['eval_no_improve'] = int(checkpoint.get('eval_no_improve', 0))

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoints_dir, exist_ok=True)

    run_log_name = os.path.join(args.output_dir, 'run_log.csv')
    log_header = 'epoch,lr,loss,loss_ce,loss_point,train_time,mae,mse,best_mae,eval_time'
    if args.start_epoch == 0:
        with open(run_log_name, "w") as f:
            f.write('# P2PNet Training Log (%s)\n' % time.strftime("%c"))
            f.write('# args: %s\n' % str(args))
            f.write(log_header + '\n')
    else:
        with open(run_log_name, "a") as f:
            f.write('# Resumed at epoch %d (%s)\n' % (args.start_epoch, time.strftime("%c")))

    print("Start training")
    print(args)
    start_time = time.time()
    writer = SummaryWriter(args.tensorboard_dir)

    best_mae = resume_state.get('best_mae', float('inf'))
    eval_no_improve = resume_state.get('eval_no_improve', 0)
    total_evals = 0
    stopped_early = False
    if args.resume:
        print('[resume] best MAE=%.4f, no_improve=%d' % (best_mae, eval_no_improve))

    for epoch in range(args.start_epoch, args.epochs):
        t1 = time.time()
        stat = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch, args.clip_max_norm
        )
        train_time = time.time() - t1

        lr_scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        loss_val = stat.get('loss', 0)
        loss_ce = stat.get('loss_ce', 0)
        loss_point = stat.get('loss_point', 0)

        writer.add_scalar('loss/loss', loss_val, epoch)
        writer.add_scalar('loss/loss_ce', loss_ce, epoch)
        writer.add_scalar('loss/loss_point', loss_point, epoch)
        writer.add_scalar('lr', current_lr, epoch)

        should_eval = (
            epoch >= args.eval_start_epoch
            and (epoch - args.eval_start_epoch) % args.eval_freq == 0
        )

        mae_val = mse_val = best_mae_val = eval_time_val = ''
        if should_eval:
            t3 = time.time()
            result = evaluate_crowd_no_overlap(
                model, data_loader_val, device, threshold=args.eval_threshold
            )
            eval_time_val = time.time() - t3
            mae_val, mse_val = result[0], result[1]

            writer.add_scalar('metric/mae', mae_val, total_evals)
            writer.add_scalar('metric/mse', mse_val, total_evals)

            if mae_val < best_mae:
                improvement = best_mae - mae_val
                best_mae = mae_val
                eval_no_improve = 0
                ckpt_state = {
                    'epoch': epoch,
                    'model': model_without_ddp.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'best_mae': best_mae,
                    'eval_no_improve': eval_no_improve,
                    'region_scale': bool(getattr(args, 'region_scale', False)),
                }
                torch.save(ckpt_state, os.path.join(args.checkpoints_dir, 'best_mae.pth'))
                torch.save(
                    ckpt_state,
                    os.path.join(args.checkpoints_dir, 'best_mae_epoch%04d.pth' % epoch),
                )
                print(
                    '>>> [ep %d] NEW best MAE: %.4f (improved by %.4f) <<<'
                    % (epoch, best_mae, improvement)
                )
            else:
                eval_no_improve += 1

            total_evals += 1
            best_mae_val = best_mae

        torch.save(
            {
                'epoch': epoch,
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'lr_scheduler': lr_scheduler.state_dict(),
                'best_mae': best_mae,
                'region_scale': bool(getattr(args, 'region_scale', False)),
                'eval_no_improve': eval_no_improve,
            },
            os.path.join(args.checkpoints_dir, 'latest.pth'),
        )

        log_line = '%d,%.7f,%.6f,%.6f,%.6f,%.2f,%s,%s,%s,%s' % (
            epoch, current_lr, loss_val, loss_ce, loss_point, train_time,
            mae_val, mse_val, best_mae_val, eval_time_val,
        )
        print(log_line)
        with open(run_log_name, "a") as f:
            f.write(log_line + '\n')

        if eval_no_improve >= args.early_stop_patience:
            print(
                '>>> Early stopping triggered: no MAE improvement for %d consecutive '
                'evaluations (total %d evals). Best MAE: %.4f <<<'
                % (eval_no_improve, total_evals, best_mae)
            )
            stopped_early = True
            break

    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    summary = [
        '\n===== Training Finished =====',
        'Total time: %s' % total_time_str,
        'Total epochs trained: %d' % (epoch + 1 if 'epoch' in dir() else 0),
        'Total evaluations: %d' % total_evals,
        'Best MAE: %.4f' % best_mae,
        'Early stopped: %s' % ('Yes' if stopped_early else 'No'),
    ]
    for line in summary:
        print(line)
        with open(run_log_name, "a") as f:
            f.write(line + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('P2PNet training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
