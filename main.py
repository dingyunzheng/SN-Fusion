import argparse
import os
import random
import sys
import warnings

# Allow running directly from repository root without editable install
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.utils.data as data
from torch.utils.data.distributed import DistributedSampler

from sn_fusion.data import MultiFocusDataset
from sn_fusion.engine import Runner, make_model


def custom_collate_fn(batch):
    elem = batch[0]
    if isinstance(elem, dict):
        result = {}
        for key in elem:
            values = [d[key] for d in batch]
            if all(v is None for v in values):
                result[key] = None
            elif isinstance(values[0], str):
                result[key] = values
            else:
                result[key] = torch.stack(values, dim=0)
        return result
    return data.dataloader.default_collate(batch)


def setup(rank, world_size, port=12365):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    backend = "nccl" if dist.is_nccl_available() else "gloo"
    dist.init_process_group(backend, rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


def main(rank, world_size, args, port):
    setup(rank, world_size, port)

    model, config = make_model(args)
    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,} ({total_params / 1e6:.2f}M)\n")

    runner = Runner(model, args, config, rank)

    if args.mode == "train":
        if rank == 0:
            print("Loading datasets...\n")

        train_cfg = config["datasets"]["train"]
        dataset_train = MultiFocusDataset(
            win=train_cfg["patch_size"],
            path=train_cfg["path"],
            aug_mode=train_cfg["aug_mode"],
            train=True,
        )
        train_sampler = DistributedSampler(
            dataset_train, num_replicas=world_size, rank=rank, shuffle=True
        )
        train_loader = data.DataLoader(
            dataset=dataset_train,
            num_workers=4,
            batch_size=train_cfg["batch_size"],
            sampler=train_sampler,
        )

        dataset_val = MultiFocusDataset(
            0, config["datasets"]["val"]["path"], aug_mode=False, train=False
        )
        val_sampler = DistributedSampler(
            dataset_val, num_replicas=world_size, rank=rank, shuffle=False
        )
        val_loader = data.DataLoader(
            dataset=dataset_val,
            num_workers=4,
            batch_size=1,
            sampler=val_sampler,
            collate_fn=custom_collate_fn,
        )

        if rank == 0:
            print(f"# of training samples: {len(dataset_train)}\n")

        runner.train(args, train_loader, val_loader)

    elif args.mode == "test":
        if args.path is None and rank == 0:
            raise ValueError("Checkpoint path (--path) must be provided for testing.")
        if len(args.cuda.split(",")) > 1 and rank == 0:
            warnings.warn(
                "Using multiple GPUs for testing may cause minor deviations in averaged metrics."
            )

        dataset_test = MultiFocusDataset(
            0, config["datasets"]["test"]["path"], aug_mode=False, train=False
        )
        test_sampler = DistributedSampler(
            dataset_test, num_replicas=world_size, rank=rank, shuffle=False
        )
        test_loader = data.DataLoader(
            dataset=dataset_test,
            num_workers=4,
            batch_size=1,
            sampler=test_sampler,
            collate_fn=custom_collate_fn,
        )
        runner.test(test_loader, "Test", args.recode)

    else:
        if args.image is None and rank == 0:
            raise ValueError(
                "Two comma-separated image paths (--image) must be provided for single_test."
            )
        if args.path is None and rank == 0:
            raise ValueError("Checkpoint path (--path) must be provided for single_test.")
        runner.single_test(args.image)

    cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SN-Fusion training, evaluation, and inference entry point."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yml",
        help="Path to the main YAML configuration file.",
    )
    parser.add_argument(
        "-c", "--cuda", type=str, default="0", help="Comma-separated GPU IDs to use."
    )
    parser.add_argument(
        "-r",
        "--recode",
        action="store_true",
        help="Enable logging, TensorBoard, and checkpoint/image saving under Recode/.",
    )
    parser.add_argument(
        "-p",
        "--path",
        type=str,
        default=None,
        help="Path to pretrained or checkpoint .pth file.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        type=str,
        default="train",
        choices=["train", "test", "single_test"],
        help="Execution mode: train, test, or single_test.",
    )
    parser.add_argument(
        "-i",
        "--image",
        type=str,
        default=None,
        help="Two comma-separated input image paths for single_test mode.",
    )

    args = parser.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda
    world_size = torch.cuda.device_count()
    port = random.randint(10000, 20000)

    mp.spawn(main, args=(world_size, args, port), nprocs=world_size, join=True)
