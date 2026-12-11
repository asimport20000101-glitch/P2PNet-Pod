import os
import random
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance
import cv2


def _apply_hsv_aug(img_pil):
    """HSV shift: random hue ±18°, saturation ±30%, value ±30%."""
    hsv = img_pil.convert('HSV')
    h, s, v = hsv.split()
    h = h.point(lambda x: (x + random.randint(-25, 25)) % 256)
    s = s.point(lambda x: max(0, min(255, x + random.randint(-76, 76))))
    v = v.point(lambda x: max(0, min(255, x + random.randint(-76, 76))))
    return Image.merge('HSV', (h, s, v)).convert('RGB')


def _apply_color_jitter(img_pil, brightness=0.3, contrast=0.3, saturation=0.3):
    """Color jitter: random brightness/contrast/saturation."""
    if random.random() > 0.5:
        img_pil = ImageEnhance.Brightness(img_pil).enhance(1 + random.uniform(-brightness, brightness))
    if random.random() > 0.5:
        img_pil = ImageEnhance.Contrast(img_pil).enhance(1 + random.uniform(-contrast, contrast))
    if random.random() > 0.5:
        img_pil = ImageEnhance.Color(img_pil).enhance(1 + random.uniform(-saturation, saturation))
    return img_pil


def _apply_blur(img_tensor, kernel_size=None):
    """Gaussian blur on tensor (simulates fog/haze)."""
    if kernel_size is None:
        kernel_size = random.choice([3, 5])
    import torchvision.transforms.functional as TF
    return TF.gaussian_blur(img_tensor, kernel_size, sigma=random.uniform(0.5, 1.5))


class SHHA(Dataset):
    def __init__(self, data_root, transform=None, train=False, patch=False, flip=False,
                 train_list_file='train.list', val_list_file='val.list', test_list_file='test.list',
                 aug_hsv=False, aug_color_jitter=False, aug_blur=False):
        self.root_path = data_root
        # generic list file names — configurable via constructor params
        if train:
            self.img_list_file = train_list_file.split(',')
        else:
            self.img_list_file = test_list_file.split(',')

        self.img_map = {}
        self.img_list = []
        # loads the image/gt pairs
        for _, train_list in enumerate(self.img_list_file):
            train_list = train_list.strip()
            with open(os.path.join(self.root_path, train_list)) as fin:
                for line in fin:
                    if len(line) < 2: 
                        continue
                    line = line.strip().split()
                    self.img_map[os.path.join(self.root_path, line[0].strip())] = \
                                    os.path.join(self.root_path, line[1].strip())
        self.img_list = sorted(list(self.img_map.keys()))
        # number of samples
        self.nSamples = len(self.img_list)
        
        self.transform = transform
        self.train = train
        self.patch = patch
        self.flip = flip
        self.aug_hsv = aug_hsv
        self.aug_color_jitter = aug_color_jitter
        self.aug_blur = aug_blur

    def __len__(self):
        return self.nSamples

    def __getitem__(self, index):
        assert index <= len(self), 'index range error'

        img_path = self.img_list[index]
        gt_path = self.img_map[img_path]
        # load image and ground truth
        img, point = load_data((img_path, gt_path), self.train)

        # --- Photometric augmentation (on PIL image, before tensor) ---
        if self.train:
            if self.aug_hsv and random.random() > 0.5:
                img = _apply_hsv_aug(img)
            if self.aug_color_jitter and random.random() > 0.5:
                img = _apply_color_jitter(img)

        # applu augumentation
        if self.transform is not None:
            img = self.transform(img)

        # Gaussian blur (on tensor, simulates fog/haze for UAV)
        if self.train and self.aug_blur and random.random() > 0.5:
            img = _apply_blur(img)

        if self.train:
            # data augmentation -> random scale
            scale_range = [0.7, 1.3]
            min_size = min(img.shape[1:])
            scale = random.uniform(*scale_range)
            # scale the image and points
            if scale * min_size > 128:
                img = torch.nn.functional.interpolate(img.unsqueeze(0), scale_factor=scale, mode='bilinear', align_corners=False).squeeze(0)
                point *= scale
        # random crop augumentaiton
        if self.train and self.patch:
            img, point = random_crop(img, point)
            for i, _ in enumerate(point):
                point[i] = torch.Tensor(point[i])
        # random flipping
        if random.random() > 0.5 and self.train and self.flip:
            # random flip
            img = torch.Tensor(img[:, :, :, ::-1].copy())
            for i, _ in enumerate(point):
                point[i][:, 0] = 128 - point[i][:, 0]

        if not self.train:
            point = [point]

        img = torch.Tensor(img)
        # pack up related infos
        target = [{} for i in range(len(point))]
        for i, _ in enumerate(point):
            target[i]['point'] = torch.Tensor(point[i])
            target[i]['orig_size'] = torch.Tensor([img.shape[1], img.shape[2]])
            target[i]['image_id'] = torch.Tensor([index]).long()
            target[i]['labels'] = torch.ones([point[i].shape[0]]).long()

        return img, target


def load_data(img_gt_path, train):
    img_path, gt_path = img_gt_path
    # load the images
    img = cv2.imread(img_path)
    img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    # load ground truth points
    points = []
    with open(gt_path) as f_label:
        for line in f_label:
            x = float(line.strip().split(' ')[0])
            y = float(line.strip().split(' ')[1])
            points.append([x, y])

    return img, np.array(points)

# random crop augumentation
def random_crop(img, den, num_patch=4):
    half_h = 128
    half_w = 128
    result_img = np.zeros([num_patch, img.shape[0], half_h, half_w])
    result_den = []
    # crop num_patch for each image
    for i in range(num_patch):
        start_h = random.randint(0, img.size(1) - half_h)
        start_w = random.randint(0, img.size(2) - half_w)
        end_h = start_h + half_h
        end_w = start_w + half_w
        # copy the cropped rect
        result_img[i] = img[:, start_h:end_h, start_w:end_w]
        # copy the cropped points
        idx = (den[:, 0] >= start_w) & (den[:, 0] <= end_w) & (den[:, 1] >= start_h) & (den[:, 1] <= end_h)
        # shift the corrdinates
        record_den = den[idx]
        record_den[:, 0] -= start_w
        record_den[:, 1] -= start_h

        result_den.append(record_den)

    return result_img, result_den