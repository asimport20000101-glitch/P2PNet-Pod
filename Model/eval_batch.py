#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch evaluation tool for P2PNet checkpoints (supports threshold & dedup radius sweeps)."""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as standard_transforms
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crowd_datasets.SHHA.SHHA import SHHA  # noqa: E402
from models import load_model_from_ckpt  # noqa: E402
import util.misc as utils  # noqa: E402


def build_loader(data_root, list_file, num_workers=4):
    transform = standard_transforms.Compose([
        standard_transforms.ToTensor(),
        standard_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_set = SHHA(data_root, train=False, transform=transform, test_list_file=list_file)
    loader = DataLoader(
        test_set,
        1,
        sampler=torch.utils.data.SequentialSampler(test_set),
        drop_last=False,
        collate_fn=utils.collate_fn_crowd,
        num_workers=num_workers,
    )
    rel_paths = [os.path.relpath(p, data_root) for p in test_set.img_list]
    subsets = [os.path.basename(os.path.dirname(p)) or 'root' for p in test_set.img_list]
    return test_set, loader, rel_paths, subsets


def dedup_keep_indices(points, scores, radius):
    """Return kept indices after greedy score-descending deduplication within radius."""
    if len(points) == 0:
        return np.empty(0, dtype=np.int64)
    if radius <= 0:
        return np.arange(len(points), dtype=np.int64)
    tree = cKDTree(points)
    order = np.argsort(-scores)
    removed = np.zeros(len(points), dtype=bool)
    kept = []
    for i in order:
        if removed[i]:
            continue
        kept.append(i)
        removed[tree.query_ball_point(points[i], radius)] = True
    return np.asarray(kept, dtype=np.int64)


def dedup_merge(points, scores, radius):
    """Greedy NMS-like point deduplication by confidence score within pixel radius."""
    return int(len(dedup_keep_indices(points, scores, radius)))


def inference_cache(weight_path, loader, rel_paths, subsets, device,
                    fpn_fusion_levels=None, region_scale=None):
    """Run forward pass once per checkpoint and cache raw predictions."""
    model, ckpt, resolved_region_scale, resolved_fpn = load_model_from_ckpt(
        weight_path, device, fpn_fusion_levels=fpn_fusion_levels, region_scale=region_scale
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    images = []
    t0 = time.time()
    for i, (samples, targets) in enumerate(loader):
        samples = samples.to(device)
        with torch.no_grad():
            outputs = model(samples)
        scores = F.softmax(outputs['pred_logits'], -1)[:, :, 1][0].cpu().numpy()
        pts = outputs['pred_points'][0].cpu().numpy()
        h = int(targets[0]['orig_size'][0])
        w = int(targets[0]['orig_size'][1])
        gt_cnt = int(targets[0]['point'].shape[0])
        images.append({
            'path': rel_paths[i],
            'subset': subsets[i],
            'gt_count': gt_cnt,
            'orig_size': (h, w),
            'scores': scores,
            'points': pts,
        })
    eval_time = time.time() - t0
    return images, n_params, eval_time, ckpt, resolved_region_scale, resolved_fpn


def _metrics(g, p):
    e = p - g
    ss_tot = float(((g - g.mean()) ** 2).sum())
    return {
        'num_images': int(len(g)),
        'MAE': round(float(np.abs(e).mean()), 4),
        'RMSE': round(float(np.sqrt((e ** 2).mean())), 4),
        'R2': round(1 - float((e ** 2).sum()) / ss_tot, 4) if ss_tot > 0 else None,
        'MAPE': round(float(np.mean(np.abs(e) / np.maximum(g, 1e-6)) * 100), 4),
        'mean_gt': round(float(g.mean()), 2),
        'mean_pred': round(float(p.mean()), 2),
    }


def summarize(images, threshold, dedup_radius):
    per_image = []
    for i, img in enumerate(images):
        scores, pts = img['scores'], img['points']
        keep = scores > threshold
        pts = pts[keep]
        sc = scores[keep]
        h, w = img['orig_size']
        inb = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        pred_cnt = dedup_merge(pts[inb], sc[inb], dedup_radius)
        gt_cnt = img['gt_count']
        per_image.append({
            'image_id': i,
            'path': img['path'],
            'subset': img['subset'],
            'gt_count': gt_cnt,
            'pred_count': int(pred_cnt),
            'abs_error': abs(pred_cnt - gt_cnt),
        })

    g = np.asarray([r['gt_count'] for r in per_image], float)
    p = np.asarray([r['pred_count'] for r in per_image], float)
    summary = dict(_metrics(g, p))
    summary['min_gt'] = float(g.min())
    summary['max_gt'] = float(g.max())

    per_subset = {}
    for sub in sorted({r['subset'] for r in per_image}):
        gs = np.asarray([r['gt_count'] for r in per_image if r['subset'] == sub], float)
        ps = np.asarray([r['pred_count'] for r in per_image if r['subset'] == sub], float)
        per_subset[sub] = _metrics(gs, ps)
    return summary, per_subset, per_image


def main():
    parser = argparse.ArgumentParser(description='P2PNet batch evaluation')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--ckpt_dir', help='directory of checkpoints (*.pth)')
    group.add_argument('--weight_path', help='single checkpoint path')
    parser.add_argument('--data_root', default='../datasets')
    parser.add_argument('--list_file', default='test.list')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='confidence threshold (default: 0.5)')
    parser.add_argument('--thresholds', type=str, default=None,
                        help='comma-separated threshold sweep (overrides --threshold)')
    parser.add_argument('--dedup_radii', type=str, default='5',
                        help='comma-separated deduplication radii in pixels (0=off, default: 5)')
    parser.add_argument('--fpn_fusion_levels', type=int, default=None, choices=[2, 3],
                        help='FPN fusion levels (default: auto-detect from checkpoint)')
    rs_grp = parser.add_mutually_exclusive_group()
    rs_grp.add_argument('--region_scale', action='store_true', dest='region_scale', default=None,
                        help='enable region-wise logit scaling (default: auto-detect)')
    rs_grp.add_argument('--no_region_scale', action='store_false', dest='region_scale',
                        help='disable region-wise logit scaling')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--gpu_id', type=int, default=0)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    thresholds = (
        [args.threshold]
        if args.thresholds is None
        else [float(t) for t in args.thresholds.split(',')]
    )
    dedup_radii = [float(r) for r in args.dedup_radii.split(',')]

    if args.ckpt_dir:
        weights = sorted(
            os.path.join(args.ckpt_dir, f)
            for f in os.listdir(args.ckpt_dir)
            if f.endswith('.pth')
        )
    else:
        weights = [args.weight_path]
    assert weights, f'No .pth found in {args.ckpt_dir}'

    print(
        f'[eval] {len(weights)} weights, list={args.list_file}, '
        f'thresholds={thresholds}, dedup_radii={dedup_radii}'
    )

    _, loader, rel_paths, subsets = build_loader(
        args.data_root, args.list_file, args.num_workers
    )
    os.makedirs(args.output_dir, exist_ok=True)

    summaries, per_image_all = [], []
    for w in weights:
        print(f'  -> {os.path.basename(w)}: running inference...', end=' ', flush=True)
        images, n_params, eval_time, ckpt, resolved_rs, resolved_fpn = inference_cache(
            w, loader, rel_paths, subsets, device,
            fpn_fusion_levels=args.fpn_fusion_levels,
            region_scale=args.region_scale,
        )
        print(f'params={n_params}, time={eval_time:.1f}s, region_scale={resolved_rs}, fpn={resolved_fpn}')
        for th in thresholds:
            for r in dedup_radii:
                s, per_subset, per_image = summarize(images, th, r)
                s.update({
                    'checkpoint': os.path.basename(w),
                    'epoch': int(ckpt['epoch']) if 'epoch' in ckpt else None,
                    'best_mae_val': float(ckpt['best_mae']) if 'best_mae' in ckpt else None,
                    'region_scale': resolved_rs,
                    'fpn_fusion_levels': resolved_fpn,
                    'params': n_params,
                    'threshold': th,
                    'dedup_radius': r,
                    'per_subset': per_subset,
                    'eval_time_s': round(eval_time, 2),
                })
                summaries.append(s)
                for row in per_image:
                    row['checkpoint'] = s['checkpoint']
                    row['threshold'] = th
                    row['dedup_radius'] = r
                per_image_all.extend(per_image)
                print(
                    f"    thr={th:.2f} r={r:g}: R2={s['R2']} "
                    f"RMSE={s['RMSE']} MAE={s['MAE']} MAPE={s['MAPE']}% "
                    f"(mean_pred={s['mean_pred']}/{s['mean_gt']})"
                )

    summaries.sort(key=lambda s: (s.get('R2') if s.get('R2') is not None else -1), reverse=True)

    stem = os.path.splitext(os.path.basename(args.list_file))[0]
    cols = [
        'checkpoint', 'epoch', 'best_mae_val', 'region_scale', 'fpn_fusion_levels',
        'params', 'threshold', 'dedup_radius', 'num_images', 'MAE', 'RMSE', 'R2',
        'MAPE', 'mean_gt', 'mean_pred', 'min_gt', 'max_gt', 'eval_time_s',
    ]
    with open(os.path.join(args.output_dir, f'eval_summary_{stem}.csv'), 'w', newline='') as f:
        wcsv = csv.DictWriter(f, fieldnames=cols)
        wcsv.writeheader()
        for s in summaries:
            wcsv.writerow({k: s.get(k) for k in cols})

    with open(os.path.join(args.output_dir, f'eval_summary_{stem}.json'), 'w') as f:
        json.dump(
            {'list_file': args.list_file, 'block': 32, 'results': summaries},
            f, indent=2, ensure_ascii=False,
        )

    cols2 = [
        'checkpoint', 'image_id', 'path', 'subset', 'threshold', 'dedup_radius',
        'gt_count', 'pred_count', 'abs_error',
    ]
    with open(os.path.join(args.output_dir, f'per_image_{stem}.csv'), 'w', newline='') as f:
        wcsv = csv.DictWriter(f, fieldnames=cols2)
        wcsv.writeheader()
        wcsv.writerows(per_image_all)

    print(f'\n[done] saved results under {args.output_dir}')


if __name__ == '__main__':
    main()
