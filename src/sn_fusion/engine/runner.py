import logging
import os
import shutil
import time
from collections import OrderedDict
from importlib import import_module

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from sn_fusion.losses import loss as loss_module
from sn_fusion.utils import (
    batch_PSNR,
    batch_SSIM,
    inv_padding,
    padding,
    window_partitionx,
    window_reversex,
)


def remove_module_dict(state_dict):
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        k = key[7:] if key.startswith("module.") else key
        new_state_dict[k] = value
    return new_state_dict


def make_model(args):
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml_load(f)

    version = config["Version"]
    model_cfg_path = os.path.join("configs", "model", f"{version.lower()}.yml")
    if not os.path.exists(model_cfg_path):
        model_cfg_path = os.path.join("configs", "model", f"{version}.yml")
    with open(model_cfg_path, "r", encoding="utf-8") as f:
        settings = yaml_load(f)

    network = import_module(f"sn_fusion.models.{version.lower()}")
    model = network.newton(settings)
    return model, config


def yaml_load(stream):
    import yaml

    return yaml.load(stream, Loader=yaml.FullLoader)


class Runner:
    def __init__(self, model, args, config, rank):
        torch.cuda.set_device(rank)
        self.config = config
        self.rank = rank

        self.model = nn.SyncBatchNorm.convert_sync_batchnorm(model).to(self.rank)
        if args.path:
            self.load_checkpoint(args)
        self.model = DDP(self.model, find_unused_parameters=True)
        if args.recode:
            if args.mode == "test":
                self.initial_test_recode(args)
            else:
                self.initial_train_recode(args)

    def make_optimizer(self):
        optim_cfg = self.config["train"]["optim"]
        lr = optim_cfg["init_lr"]
        wd = optim_cfg["weight_decay"]
        betas = optim_cfg["betas"]
        if optim_cfg["type"] == "AdamW":
            return torch.optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=wd, betas=betas
            )
        return torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=wd, betas=betas
        )

    def make_loss(self):
        loss_type = self.config["train"]["loss_type"]
        if loss_type == "mse":
            return nn.MSELoss()
        if loss_type == "mix1":
            return loss_module.MIX1Loss()
        if loss_type == "mix2":
            return loss_module.MIX2Loss()
        if loss_type == "mix3":
            return loss_module.MIX3Loss()
        if loss_type == "Charbonnier":
            return loss_module.CharbonnierLoss()
        if loss_type == "l1":
            return nn.L1Loss()
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    def make_scheduler(self, optimizer, current_idx, train_loader):
        optim_cfg = self.config["train"]["optim"]
        sched_type = optim_cfg["scheduler_type"]
        total_iters = len(train_loader) * self.config["train"]["epoch"]
        if sched_type == "linear":
            end_factor = optim_cfg["final_lr"] / optim_cfg["init_lr"]
            return torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=end_factor,
                total_iters=total_iters,
                last_epoch=current_idx - 1,
            )
        if sched_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_iters,
                eta_min=optim_cfg["final_lr"],
                last_epoch=current_idx - 1,
            )
        raise ValueError(f"Unsupported scheduler_type: {sched_type}")

    def initial_test_recode(self, args):
        self.save_path = os.path.join(
            "Recode",
            f"Test-{self.config['Version']}-{self.checkpoints['current_idx']}",
        )
        if self.rank == 0:
            os.makedirs(self.save_path, exist_ok=True)
            logging.basicConfig(
                filename=os.path.join(self.save_path, "test_recode.log"),
                format="%(asctime)s %(message)s",
                level=logging.INFO,
            )
        else:
            logging.disable(logging.CRITICAL)

    def initial_train_recode(self, args):
        timestr = time.strftime("%Y%m%d-%H%M%S")[4:]
        if self.rank == 0:
            self.save_path = os.path.join(
                "Recode", f"Train-{self.config['Version']}-{timestr}"
            )
            os.makedirs(self.save_path, exist_ok=True)
            shutil.copy(
                args.config,
                os.path.join(self.save_path, os.path.basename(args.config)),
            )
            self.writer = SummaryWriter(log_dir=self.save_path)
            logging.basicConfig(
                filename=os.path.join(self.save_path, "train_recode.log"),
                format="%(asctime)s %(message)s",
                level=logging.INFO,
            )
            logging.info(self.config)
            logging.info("Pretrained: %s\n", args.path)
        else:
            self.writer = None
            logging.disable(logging.CRITICAL)

    def load_checkpoint(self, args):
        self.checkpoints = torch.load(args.path, map_location=f"cuda:{self.rank}")
        if self.rank == 0:
            print(f"Loading checkpoint: {args.path}")
            missing_keys, unexpected_keys = self.model.load_state_dict(
                remove_module_dict(self.checkpoints["model_state_dict"]),
                strict=True,
            )
            if missing_keys:
                print(f"Missing keys: {missing_keys}")
            if unexpected_keys:
                print(f"Unexpected keys: {unexpected_keys}")
            print("Model loaded.")

    def save_checkpoint(self, current_epoch, current_idx, model_state, optim_state, path):
        if self.rank == 0:
            checkpoint = {
                "current_epoch": current_epoch,
                "current_idx": current_idx,
                "model_state_dict": model_state,
                "optimizer_state_dict": optim_state,
            }
            torch.save(checkpoint, path)

    @staticmethod
    def save_img(img, save_path):
        img_np = np.uint8(img[0].cpu().numpy() * 255)
        img_np = np.transpose(img_np, (1, 2, 0))
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, img_np)

    @staticmethod
    def average_loss(loss):
        dist.all_reduce(loss, op=dist.ReduceOp.SUM)
        loss /= dist.get_world_size()
        return loss.item()

    def average_metrics(self, tmp_results):
        all_results = {}
        for key, values in tmp_results.items():
            local_data = torch.tensor(values, dtype=torch.float32, device=self.rank)
            all_data = [
                torch.zeros_like(local_data) for _ in range(dist.get_world_size())
            ]
            dist.all_gather(all_data, local_data)
            gathered_data = torch.cat(all_data)
            all_results[key] = gathered_data.mean().item()
        return all_results

    def train(self, args, train_loader, val_loader):
        optimizer = self.make_optimizer()
        loss_function = self.make_loss().to(self.rank)

        if args.path and self.config["train"]["load"]["inherit"]:
            optimizer.load_state_dict(self.checkpoints["optimizer_state_dict"])
            current_epoch = self.checkpoints["current_epoch"]
            current_idx = self.checkpoints["current_idx"]
        else:
            current_epoch = 0
            current_idx = 0

        scheduler = self.make_scheduler(optimizer, current_idx, train_loader)
        remaining_epochs = self.config["train"]["epoch"] - current_epoch

        self.model.train()
        for epoch_idx in range(remaining_epochs):
            epoch = epoch_idx + current_epoch
            total_loss = 0.0

            train_loader.sampler.set_epoch(epoch)
            batch_list = tqdm(train_loader) if self.rank == 0 else train_loader

            for input_data in batch_list:
                current_lr = round(optimizer.param_groups[0]["lr"], 7)

                fusion_input = torch.cat(
                    [input_data["focus1"].to(self.rank), input_data["focus2"].to(self.rank)],
                    dim=1,
                )
                output = self.model(fusion_input)
                optimizer.zero_grad()
                loss = loss_function(output, input_data["HQ"].to(self.rank))
                total_loss += loss.data.item()
                loss.backward()

                if self.config["train"]["clip_grad"]:
                    nn.utils.clip_grad_norm_(self.model.parameters(), 0.01)
                optimizer.step()
                scheduler.step()
                current_idx += 1

                if self.rank == 0:
                    batch_list.set_description(
                        f"epoch:{epoch + 1} iter:{current_idx} "
                        f"loss:{loss.data.item():.4f} lr:{current_lr:.6f}"
                    )

                if current_idx % self.config["val"]["freq"] == 0:
                    self.test(val_loader, "Validation")
                    self.model.train()

                if args.recode and self.rank == 0:
                    self.writer.add_scalar("loss", loss.data.item(), current_idx)
                    if current_idx % self.config["save"]["auto_freq"] == 0:
                        ckpt_path = os.path.join(self.save_path, "model_current.pth")
                        self.save_checkpoint(
                            epoch,
                            current_idx,
                            self.model.state_dict(),
                            optimizer.state_dict(),
                            ckpt_path,
                        )
                    if current_idx % self.config["save"]["freq"] == 0:
                        ckpt_path = os.path.join(
                            self.save_path, f"model{current_idx}.pth"
                        )
                        self.save_checkpoint(
                            epoch,
                            current_idx,
                            self.model.state_dict(),
                            optimizer.state_dict(),
                            ckpt_path,
                        )

            if args.recode:
                avg_loss = (
                    self.average_loss(torch.tensor(total_loss).cuda(self.rank))
                    / len(train_loader)
                )
                logging.info(
                    "[idx %d][epoch %d] avg_loss: %.4f lr: %.6f",
                    current_idx + 1,
                    epoch + 1,
                    avg_loss,
                    current_lr,
                )

    def test_iter(self, input_data, windows):
        fusion_input = torch.cat([input_data["focus1"], input_data["focus2"]], dim=1)

        if windows < 0:
            lq, pad = padding(8, fusion_input)
            start_time = time.perf_counter()
            output = self.model(lq.to(self.rank))
            end_time = time.perf_counter()
            output = inv_padding(pad, output)
        else:
            _, _, H, W = fusion_input.shape
            lq_re, batch_list, size_info = window_partitionx(fusion_input, windows)
            start_time = time.perf_counter()
            output = self.model(lq_re.to(self.rank))
            end_time = time.perf_counter()
            output = window_reversex(output, windows, H, W, batch_list, size_info)

        cal_time = end_time - start_time
        output = torch.where(torch.abs(output) > 2.0, 0.0, output)
        output = torch.clip(output, 0, 1)
        return output, cal_time

    def test(self, test_loader, testset, save_img=False):
        if self.rank == 0:
            print(f"======= test_{testset} ========")
            logging.info("======= test_%s ========", testset)

        if save_img and self.rank == 0:
            folder = os.path.join(self.save_path, testset)
            os.makedirs(folder, exist_ok=True)

        self.model.eval()
        tmp_results = {"Time": []}
        has_target = False

        with torch.no_grad():
            batch_list = tqdm(test_loader) if self.rank == 0 else test_loader
            for _, input_data in enumerate(batch_list):
                output, cal_time = self.test_iter(
                    input_data, self.config["val"]["windows"]
                )
                filename = input_data["filename"][0]

                if save_img and self.rank == 0:
                    save_path = os.path.join(folder, filename)
                    self.save_img(output, save_path)

                if input_data["HQ"] is not None:
                    if not has_target:
                        has_target = True
                        tmp_results["PSNR"] = []
                        tmp_results["SSIM"] = []

                    hq = input_data["HQ"].to(self.rank)
                    psnr = batch_PSNR(hq, output)
                    ssim = batch_SSIM(hq, output)

                    tmp_results["PSNR"].append(psnr)
                    tmp_results["SSIM"].append(ssim)

                    if self.rank == 0:
                        batch_list.set_description(f"PSNR:{psnr:.2f}")

                tmp_results["Time"].append(cal_time)

        aver_results = self.average_metrics(tmp_results)
        if self.rank == 0:
            for key, val in aver_results.items():
                logging.info("%s metric value: %.4f", key, val)
                print(f"{key} metric value: {val:.4f}")
            print()

    @staticmethod
    def load_single_img(path):
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Failed to load image: {path}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
        img_rgb = torch.from_numpy(img_rgb.transpose((2, 0, 1))).float()
        return img_rgb.unsqueeze(0)

    def single_test(self, image_path):
        if self.rank == 0:
            print(f"======= single test for {image_path} ========")

        paths = image_path.split(",") if isinstance(image_path, str) else image_path
        if len(paths) != 2:
            raise ValueError(
                "For multi-focus fusion, provide two image paths separated by a comma."
            )

        path1 = paths[0].strip()
        path2 = paths[1].strip()
        img1 = self.load_single_img(path1)
        img2 = self.load_single_img(path2)

        dir_path = os.path.dirname(path1)
        file_name1 = os.path.splitext(os.path.basename(path1))[0]
        file_name2 = os.path.splitext(os.path.basename(path2))[0]
        save_path = os.path.join(dir_path, f"{file_name1}_{file_name2}_fused.png")

        self.model.eval()
        with torch.no_grad():
            output, _ = self.test_iter(
                {"focus1": img1, "focus2": img2}, self.config["val"]["windows"]
            )
            self.save_img(output, save_path)
        if self.rank == 0:
            print(f"Saved fused image to: {save_path}")
