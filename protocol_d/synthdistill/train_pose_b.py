'''
Source code for training SynthDistill (IJCB 2023):
SynthDistill: Face Recognition with Knowledge Distillation from Synthetic Data
'''
import os,sys
sys.path.append(os.getcwd())

import torch
import random
import numpy as np
from tqdm import tqdm
import math
import argparse

seed=2021
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("************ NOTE: The torch device is:", device)


parser = argparse.ArgumentParser(description='SynthDistill: Face Recognition with Knowledge Distillation from Synthetic Data')
parser.add_argument('--model', metavar='<model>', type= str, default='TinyFaR_A',
                    help='TinyFaR_A,TinyFaR_B,TinyFaR_C')
parser.add_argument('--resampling_coef', metavar='<resampling_coef>', type= float, default=1.0,
                    help='resampling coefficient')

parser.add_argument('--pose_ratio', type=float, default=0.05, help='Fraction of pose-edited faces')
parser.add_argument("--smoke_test", action="store_true")
args = parser.parse_args()
pose_ratio = args.pose_ratio
resampling_coef = args.resampling_coef


batch_size = 128
num_epochs = 17
iterations_per_epoch_train = int(1e6 / batch_size)
iterations_per_epoch_val = int(1e4 / batch_size)

# Save the results in the following folder.
results_path = 'results_pose_b'
os.makedirs(results_path, exist_ok= True)
checkpoint_path = os.path.join(results_path, "checkpoint_latest.pt")

if not os.path.exists(checkpoint_path):
    with open(results_path + '/log_train.txt', 'w') as f:
        pass

    with open(results_path + '/log.csv', 'w') as f:
        f.write("epoch, loss_test_MSE, loss_test_cos, loss_test\n")
#========================================================

#=================== import Network =====================
from src.Network import LightNetwork
if args.model=='TinyFaR_A':
    light_model = LightNetwork(model_name='tinynet_a')
elif args.model=='TinyFaR_B':
    light_model = LightNetwork(model_name='tinynet_b')
elif args.model=='TinyFaR_C':
    light_model = LightNetwork(model_name='tinynet_c')
print('light_model # params', sum(p.numel() for p in light_model.parameters()))
light_model.to(device)

from src.ArcFace import get_FaceRecognition_transformer
large_model= get_FaceRecognition_transformer(device)

#=================== StyleGAN
sys.path.append('./stylegan3') # git clone https://github.com/NVlabs/stylegan3

import pickle
import torch_utils

path_stylegan = './stylegan2-ffhq-256x256.pkl'
with open(path_stylegan, 'rb') as f:
    StyleGAN = pickle.load(f)['G_ema']
    # StyleGAN.to(device)
    # StyleGAN.eval()
    StyleGAN_synthesis = StyleGAN.synthesis
    StyleGAN_mapping   = StyleGAN.mapping
    StyleGAN_synthesis.eval()
    StyleGAN_mapping.eval()
    StyleGAN_synthesis.to(device)
    StyleGAN_mapping.to(device)
z_dim_StyleGAN = StyleGAN.z_dim
from src.Crop import Crop_and_resize
#========================================================

#=================== Optimizers =========================
MSELoss = torch.nn.MSELoss(reduction ='mean')
#========================================================



#=================== Optimizers =========================
lr = 0.001
optimizer = torch.optim.Adam(light_model.parameters(), lr=lr)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
start_epoch = 0

if os.path.exists(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    light_model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])

    start_epoch = checkpoint["epoch"] + 1

    random.setstate(checkpoint["python_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    torch.set_rng_state(checkpoint["torch_rng"].cpu())
    torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])

    print(f"Resuming training from epoch {start_epoch}")
#========================================================



######################################################################


# EXPERIMENT B: Fixed-rate pose-aware sampling
import csv
from pathlib import Path

pose_root = Path(__file__).resolve().parent.parent / "pose_sampling"

with open(pose_root / "edited_20000/selected_candidates.csv") as f:
    pose_records = list(csv.DictReader(f))

pool_W = np.load(pose_root / "pool_20000/latents.npy")
direction_np = np.load(
    pose_root / "pool_1024/yaw_direction.npy"
).astype(np.float32)

pose_scale = float(np.std(pool_W[:1024] @ direction_np))

pose_base = torch.tensor(
    np.stack([
        pool_W[int(r["source_id"])]
        for r in pose_records
    ]),
    dtype=torch.float32,
    device=device
)

pose_alpha = torch.tensor(
    [float(r["alpha"]) for r in pose_records],
    dtype=torch.float32,
    device=device
)

pose_direction = torch.tensor(
    direction_np,
    dtype=torch.float32,
    device=device
)

assert 0 <= pose_ratio <= 1
assert len(pose_base) > 0
assert pose_base.shape[1] == StyleGAN.w_dim
assert StyleGAN.num_ws >= 4

pose_count = round(batch_size * pose_ratio)

print("EXPERIMENT B")
print("Available edited faces:", len(pose_base))
print("Pose ratio:", pose_ratio)
print("Edited faces per batch:", pose_count)
print("Results path:", results_path)

# Prevent accidentally overwriting the completed baseline.
baseline_dir = Path(__file__).resolve().parent / "results_full"
if Path(results_path).resolve() == baseline_dir.resolve():
    raise RuntimeError(
        "Experiment B is pointing to results_full. "
        "Configure a separate output folder before training."
    )

print('learning rate = ', str(lr))

for epoch in tqdm(range(start_epoch, num_epochs)):
    light_model.train()
    # large_model.eval()
    for itr in range(iterations_per_epoch_train):

        with torch.no_grad():
            # Generate batch of latent vectors
            noise = torch.randn(batch_size, z_dim_StyleGAN, device=device)
            # generate w from noise(z)
            w = StyleGAN_mapping(z=noise, c=None, truncation_psi=1.0).detach()

            # Replace a fixed fraction with selected profile faces.
            if pose_count > 0:
                ids = torch.randint(
                    len(pose_base),
                    (pose_count,),
                    device=device
                )

                pose_w = pose_base[ids].unsqueeze(1).repeat(
                    1, StyleGAN.num_ws, 1
                )

                # Apply the saved edit to the first four layers.
                pose_w[:, :4, :] += (
                    pose_alpha[ids].view(-1, 1, 1)
                    * pose_scale
                    * pose_direction.view(1, 1, -1)
                )

                w[-pose_count:] = pose_w

            # # syntheise images from w
            img = StyleGAN_synthesis(w).detach()
            # img = StyleGAN(z=noise, c=None, truncation_psi=1.0).detach()
            # clamp values for generated images prior to feature extractor
            img = torch.clamp(img, min=-1, max=1)
            img = (img + 1) / 2.0 # range: (0,1)
            img = Crop_and_resize(img)

        # ================== forward  =================
        emb_light = light_model((img- 0.5) / 0.5)
        with torch.no_grad():
            emb_large = large_model.transform(img*255.)

        MSE = MSELoss(emb_light, emb_large)
        cos = torch.nn.CosineSimilarity()(emb_light, emb_large).mean()

        loss = MSE
        # ================== backward =================
        optimizer.zero_grad()
        loss.backward()#(retain_graph=True)
        optimizer.step()
        #==============================================

        cos_sim =  torch.nn.CosineSimilarity()(emb_light, emb_large)
        coef = (cos_sim + 1)/2.0
        # Original similarity-based perturbation, retaining W+ edits.
        delta = coef.unsqueeze(1) * resampling_coef * torch.randn(
            batch_size, StyleGAN.w_dim, device=device
        )
        w = w + delta.unsqueeze(1)


        with torch.no_grad():
            # Generate batch of latent vectors
            # noise = noise[indx_wrost_sim] + 0.1 * torch.randn(batch_size, z_dim_StyleGAN, device=device)
            # generate w from noise(z)
            # w = StyleGAN_mapping(z=noise, c=None, truncation_psi=1.0).detach()
            # # syntheise images from w
            img = StyleGAN_synthesis(w).detach()
            # img = StyleGAN(z=noise, c=None, truncation_psi=1.0).detach()
            # clamp values for generated images prior to feature extractor
            img = torch.clamp(img, min=-1, max=1)
            img = (img + 1) / 2.0 # range: (0,1)
            img = Crop_and_resize(img)

        # ================== forward  =================
        emb_light = light_model((img- 0.5) / 0.5)
        with torch.no_grad():
            emb_large = large_model.transform(img*255.)

        MSE = MSELoss(emb_light, emb_large)
        cos = torch.nn.CosineSimilarity()(emb_light, emb_large).mean()

        loss = MSE
        # ================== backward =================
        optimizer.zero_grad()
        loss.backward()#(retain_graph=True)
        optimizer.step()
        #==============================================

        if args.smoke_test and itr == 1:
            print(
                "SMOKE TEST PASSED: 2 iterations, 4 optimizer updates",
                flush=True
            )
            raise SystemExit(0)

        if itr%500==0:
            print('epoch = '+ str(epoch) + ', iteration = ' + str(itr) + ', loss = ' + str(loss.item()), flush=True)
            with open(results_path + '/log_train.txt','a') as f:
                f.write('epoch = '+ str(epoch) + ', iteration = ' + str(itr) + ', loss = ' + str(loss.item()) + '\n')

    light_model.eval()
    # large_model.eval()

    torch.save(light_model.state_dict(),  results_path + '/light_model_' +str(epoch)+'.pt')

    loss_test = loss_test_cos = loss_test_MSE = 0
    for itr in range(iterations_per_epoch_val):
        with torch.no_grad():
            # Generate batch of latent vectors
            noise = torch.randn(batch_size, z_dim_StyleGAN, device=device)
            # generate w from noise(z)
            w = StyleGAN_mapping(z=noise, c=None, truncation_psi=1.0).detach()
            # syntheise images from w
            img = StyleGAN_synthesis(w).detach()
            # img = StyleGAN(z=noise, c=None, truncation_psi=1.0).detach()
            # clamp values for generated images prior to feature extractor0
            img = torch.clamp(img, min=-1, max=1)
            img = (img + 1) / 2.0 # range: (0,1)
            img = Crop_and_resize(img)

            # ================== forward  =================
            emb_light = light_model((img- 0.5) / 0.5)
            emb_large = large_model.transform(img*255.)
            MSE = MSELoss(emb_light, emb_large)
            cos = torch.nn.CosineSimilarity()(emb_light, emb_large).mean()

            loss = MSE

            loss_test_MSE  += MSE.item()
            loss_test_cos += cos.item()
            loss_test     += loss.item()

    with open(results_path + '/log.csv', 'a') as f:
        f.write(f"{epoch}, {loss_test_MSE/iterations_per_epoch_val}, {loss_test_cos/iterations_per_epoch_val}, {loss_test/iterations_per_epoch_val}\n")

    # Update schedulers
    scheduler.step()
    checkpoint = {
        "epoch": epoch,
        "model": light_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }

    temp_path = checkpoint_path + ".tmp"
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, checkpoint_path)

    print(f"Saved resumable checkpoint for epoch {epoch}")
