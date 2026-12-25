import os
import logging
import torch
import os,sys
sys.path.append(os.getcwd())
sys.path.append('insightface/recognition/arcface_torch')
import argparse
from eval import verification
from torch.utils.tensorboard import SummaryWriter
from typing import List

from utils.utils_callbacks import CallBackVerification
logging.getLogger().setLevel(logging.INFO)

import torch.distributed as distributed
assert torch.__version__ >= "1.12.0", "In order to enjoy the features of the new torch, \
we have upgraded the torch to 1.12.0. torch before than 1.12.0 may not work in the future."

try:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    distributed.init_process_group("nccl")
except KeyError:
    rank = 0
    local_rank = 0
    world_size = 1
    distributed.init_process_group(
        backend="nccl",
        init_method="tcp://127.0.0.1:12584",
        rank=rank,
        world_size=world_size,
    )

summary_writer = (
    SummaryWriter(log_dir=os.path.join('test_summary', "tensorboard"))
    if rank == 0
    else None
)

wandb_logger = None

parser = argparse.ArgumentParser(description='SynthDistill: Face Recognition with Knowledge Distillation from Synthetic Data')
parser.add_argument('--model', metavar='<model>', type= str, default='TinyFaR_A',
                    help='TinyFaR_A,TinyFaR_B,TinyFaR_C')

parser.add_argument('--path', metavar='<path>', type= str, default='model.pth',
                    help='ABsolute path to the model file')

parser.add_argument('--datasets', nargs='+',
                    default=["lfw", "calfw", "cplfw", "cfp_fp", "agedb_30"],
                    help='List of datasets')
args = parser.parse_args()

callback_verification = CallBackVerification(
    val_targets=args.datasets
    , rec_prefix="binaries/",
    summary_writer=summary_writer, wandb_logger = wandb_logger
    )


#=================== import Network =====================
from src.Network import LightNetwork
if args.model=='TinyFaR_A':
    light_model = LightNetwork(model_name='tinynet_a')
elif args.model=='TinyFaR_B':
    light_model = LightNetwork(model_name='tinynet_b')
elif args.model=='TinyFaR_C':
    light_model = LightNetwork(model_name='tinynet_c')
print('light_model # params', sum(p.numel() for p in light_model.parameters()))


st_dict = torch.load(args.path, map_location='cpu')

light_model.load_state_dict(st_dict, strict=True)

light_model.eval()

print("Loaded model, starting verification....")
callback_verification(1000, light_model)
