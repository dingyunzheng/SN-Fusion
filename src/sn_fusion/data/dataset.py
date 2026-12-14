import os
import random

import cv2
import numpy as np
import torch
import torch.utils.data as udata


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class MultiFocusDataset(udata.Dataset):
    """Dataset for multi-focus image fusion with paired source images and optional targets."""

    def __init__(self, win, path, aug_mode, train=True):
        super().__init__()
        self.train = train
        self.win = win
        self.aug_mode = aug_mode
        self.focus1_list = []
        self.focus2_list = []
        self.hq_list = []

        focus1_dir = os.path.join(path, "focus1")
        focus2_dir = os.path.join(path, "focus2")

        if not os.path.exists(focus1_dir):
            focus1_dir = os.path.join(path, "source_1")
        if not os.path.exists(focus2_dir):
            focus2_dir = os.path.join(path, "source_2")

        if not os.path.exists(focus1_dir):
            raise ValueError(f"Cannot find focus1 or source_1 directory in {path}")
        if not os.path.exists(focus2_dir):
            raise ValueError(f"Cannot find focus2 or source_2 directory in {path}")

        self.focus1_list = sorted(
            os.path.join(focus1_dir, f)
            for f in os.listdir(focus1_dir)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        )
        self.focus2_list = sorted(
            os.path.join(focus2_dir, f)
            for f in os.listdir(focus2_dir)
            if f.lower().endswith(IMAGE_EXTENSIONS)
        )

        if len(self.focus1_list) != len(self.focus2_list):
            raise ValueError(
                f"Mismatch: {len(self.focus1_list)} images in focus1/source_1, "
                f"but {len(self.focus2_list)} images in focus2/source_2"
            )

        hq_dir = os.path.join(path, "target")
        if os.path.exists(hq_dir):
            self.hq_list = sorted(
                os.path.join(hq_dir, f)
                for f in os.listdir(hq_dir)
                if f.lower().endswith(IMAGE_EXTENSIONS)
            )
        else:
            self.hq_list = [None] * len(self.focus1_list)

    def augment(self, focus1, focus2, hq):
        hflip = random.random() < 0.5
        vflip = random.random() < 0.5
        rotate = random.random() < 0.3

        if hflip:
            focus1 = torch.flip(focus1, dims=[2]).clone()
            focus2 = torch.flip(focus2, dims=[2]).clone()
            if hq is not None:
                hq = torch.flip(hq, dims=[2]).clone()
        if vflip:
            focus1 = torch.flip(focus1, dims=[1]).clone()
            focus2 = torch.flip(focus2, dims=[1]).clone()
            if hq is not None:
                hq = torch.flip(hq, dims=[1]).clone()

        if rotate:
            k = random.randint(1, 3)
            focus1 = torch.rot90(focus1, k, dims=[1, 2]).clone()
            focus2 = torch.rot90(focus2, k, dims=[1, 2]).clone()
            if hq is not None:
                hq = torch.rot90(hq, k, dims=[1, 2]).clone()

        return focus1, focus2, hq

    def get_patch_random(self, focus1, focus2, hq):
        win = self.win
        h, w = focus1.shape[1:3]

        if h < win or w < win:
            scale = max(win / h, win / w) * 1.01
            new_h = max(int(h * scale) + 1, win)
            new_w = max(int(w * scale) + 1, win)

            focus1_np = cv2.resize(
                focus1.permute(1, 2, 0).numpy(),
                (new_w, new_h),
                interpolation=cv2.INTER_LINEAR,
            )
            focus2_np = cv2.resize(
                focus2.permute(1, 2, 0).numpy(),
                (new_w, new_h),
                interpolation=cv2.INTER_LINEAR,
            )

            focus1 = torch.from_numpy(focus1_np).permute(2, 0, 1).float()
            focus2 = torch.from_numpy(focus2_np).permute(2, 0, 1).float()

            if hq is not None:
                hq_np = cv2.resize(
                    hq.permute(1, 2, 0).numpy(),
                    (new_w, new_h),
                    interpolation=cv2.INTER_LINEAR,
                )
                hq = torch.from_numpy(hq_np).permute(2, 0, 1).float()

            h, w = new_h, new_w

        x = random.randrange(0, w - win + 1)
        y = random.randrange(0, h - win + 1)
        focus1 = focus1[:, y : y + win, x : x + win]
        focus2 = focus2[:, y : y + win, x : x + win]
        if hq is not None:
            hq = hq[:, y : y + win, x : x + win]
        return focus1, focus2, hq

    def load_file(self, idx):
        focus1_data = cv2.imread(self.focus1_list[idx])
        if focus1_data is None:
            raise ValueError(f"Failed to load focus1 image: {self.focus1_list[idx]}")
        focus1_data = cv2.cvtColor(focus1_data, cv2.COLOR_BGR2RGB)

        focus2_data = cv2.imread(self.focus2_list[idx])
        if focus2_data is None:
            raise ValueError(f"Failed to load focus2 image: {self.focus2_list[idx]}")
        focus2_data = cv2.cvtColor(focus2_data, cv2.COLOR_BGR2RGB)

        filename = os.path.basename(self.focus1_list[idx])

        hq_data = None
        if self.hq_list[idx] is not None:
            hq_data = cv2.imread(self.hq_list[idx])
            if hq_data is None:
                raise ValueError(f"Failed to load target image: {self.hq_list[idx]}")
            hq_data = cv2.cvtColor(hq_data, cv2.COLOR_BGR2RGB)

        return focus1_data, focus2_data, hq_data, filename

    @staticmethod
    def totensor(img):
        img = np.ascontiguousarray(img).transpose(2, 0, 1)
        return torch.from_numpy(img).float() / 255.0

    def __len__(self):
        return len(self.focus1_list)

    def __getitem__(self, idx):
        try:
            focus1_data, focus2_data, hq_data, filename = self.load_file(idx)
            focus1_data = self.totensor(focus1_data)
            focus2_data = self.totensor(focus2_data)

            if hq_data is not None:
                hq_data = self.totensor(hq_data)

            if self.train:
                if self.aug_mode:
                    focus1_data, focus2_data, hq_data = self.augment(
                        focus1_data, focus2_data, hq_data
                    )
                focus1_data, focus2_data, hq_data = self.get_patch_random(
                    focus1_data, focus2_data, hq_data
                )

            return {
                "HQ": hq_data,
                "focus1": focus1_data,
                "focus2": focus2_data,
                "filename": filename,
            }
        except Exception as e:
            print(
                f"Error loading sample {idx} ({type(e).__name__}: {e}) "
                f"[focus1={self.focus1_list[idx]}, focus2={self.focus2_list[idx]}]"
            )
            raise
