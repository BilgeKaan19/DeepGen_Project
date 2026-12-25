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
results_path = 'results_pose_d'
if args.smoke_test:
    results_path = 'results_pose_d_smoke'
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


# EXPERIMENT D: Combined adaptive pose-aware sampling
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

print("EXPERIMENT D")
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


# EXPERIMENT C: fixed, pose-balanced probe set.
probe_indices = np.load(pose_root / "probe_indices_c.npy")
assert probe_indices.shape == (4, 64)

probe_w = torch.tensor(
    pool_W[probe_indices],
    dtype=torch.float32,
    device=device
)

def evaluate_pose_probe_c():
    """Mean teacher-student cosine disagreement per yaw bin."""
    light_model.eval()
    errors = np.zeros(4, dtype=np.float64)

    with torch.no_grad():
        for b in range(4):
            for start in range(0, 64, 8):
                latent = probe_w[b, start:start+8]
                w_probe = latent.unsqueeze(1).repeat(
                    1, StyleGAN.num_ws, 1
                )

                img_probe = StyleGAN_synthesis(
                    w_probe, noise_mode="const"
                )
                img_probe = (img_probe.clamp(-1, 1) + 1) / 2
                img_probe = Crop_and_resize(img_probe)

                student = light_model(
                    (img_probe - 0.5) / 0.5
                )
                teacher = large_model.transform(
                    img_probe * 255.
                )

                disagreement = 1 - torch.nn.functional.cosine_similarity(
                    student, teacher, dim=1
                )
                errors[b] += disagreement.sum().item()

            errors[b] /= 64

    return errors



# Load pose-labeled training pools.
bin_file = np.load(pose_root / "training_bins_d.npz")

training_bins = [
    torch.tensor(
        bin_file[f"bin_{b}"],
        dtype=torch.long,
        device=device
    )
    for b in range(4)
]

pose_pool_W = torch.tensor(
    pool_W, dtype=torch.float32, device=device
)

# Initial probabilities emphasize difficult poses.
initial_probs = np.array(
    [0.10, 0.15, 0.25, 0.50],
    dtype=np.float64
)

pose_probabilities = initial_probs.copy()
adaptive_ratio = float(pose_ratio)
pose_error_ema = None

# Restore all adaptive variables when resuming.
if start_epoch > 0:
    adaptive_ratio = float(checkpoint["adaptive_pose_ratio"])
    pose_error_ema = np.asarray(
        checkpoint["pose_error_ema"], dtype=np.float64
    )
    pose_probabilities = np.asarray(
        checkpoint["pose_probabilities"], dtype=np.float64
    )

def sample_pose_latents_d(n):
    """Sample W+ latents according to adaptive pose probabilities."""
    chosen_bins = torch.multinomial(
        pose_probs_gpu, n, replacement=True
    )

    output = torch.empty(
        n, StyleGAN.num_ws, StyleGAN.w_dim,
        device=device
    )

    for b in range(4):
        positions = torch.where(chosen_bins == b)[0]
        count = positions.numel()

        if count == 0:
            continue

        if b < 3:
            # Sample original StyleGAN latents from this yaw bin.
            choices = torch.randint(
                len(training_bins[b]),
                (count,),
                device=device
            )
            indices = training_bins[b][choices]

            output[positions] = (
                pose_pool_W[indices]
                .unsqueeze(1)
                .repeat(1, StyleGAN.num_ws, 1)
            )

        else:
            # Extreme bin: 80% edited, 20% natural profiles.
            edit_mask = (
                torch.rand(count, device=device) < 0.80
            )

            n_edit = int(edit_mask.sum().item())
            n_natural = count - n_edit

            if n_edit:
                ids = torch.randint(
                    len(pose_base),
                    (n_edit,),
                    device=device
                )

                edited = (
                    pose_base[ids]
                    .unsqueeze(1)
                    .repeat(1, StyleGAN.num_ws, 1)
                )

                edited[:, :4, :] += (
                    pose_alpha[ids].view(-1, 1, 1)
                    * pose_scale
                    * pose_direction.view(1, 1, -1)
                )

                output[positions[edit_mask]] = edited

            if n_natural:
                choices = torch.randint(
                    len(training_bins[3]),
                    (n_natural,),
                    device=device
                )
                indices = training_bins[3][choices]

                output[positions[~edit_mask]] = (
                    pose_pool_W[indices]
                    .unsqueeze(1)
                    .repeat(1, StyleGAN.num_ws, 1)
                )

    return output


def update_sampler_d(errors, old_ema, old_probs, old_ratio):
    """Update pose distribution and total sampling fraction."""

    errors = np.asarray(errors, dtype=np.float64)

    # Smooth pose-specific disagreement.
    ema = (
        errors.copy()
        if old_ema is None
        else 0.7 * old_ema + 0.3 * errors
    )

    # Softmax with an initial high-yaw prior.
    logits = np.log(initial_probs) + (
        ema - ema.mean()
    ) / 0.06

    weights = np.exp(logits - logits.max())
    target_probs = weights / weights.sum()

    # 10% uniform exploration prevents sampling collapse.
    target_probs = (
        0.90 * target_probs + 0.10 * np.ones(4) / 4
    )

    # Smooth changes across epochs.
    next_probs = (
        0.60 * old_probs + 0.40 * target_probs
    )
    next_probs /= next_probs.sum()

    # Compare difficult poses against easier poses.
    difficult = (ema[2] + ema[3]) / 2
    easy = (ema[0] + ema[1]) / 2
    gap = difficult - easy

    # Adapt overall fraction around Experiment B's 5%.
    target_ratio = float(np.clip(
        0.05 * np.exp(np.clip(gap / 0.08, -2, 2)),
        0.02,
        0.10
    ))

    next_ratio = (
        0.50 * old_ratio + 0.50 * target_ratio
    )

    return ema, next_probs, next_ratio


print("Combined adaptive four-bin sampling enabled", flush=True)
print("Initial probabilities:", initial_probs.tolist(), flush=True)

print('learning rate = ', str(lr))

for epoch in tqdm(range(start_epoch, num_epochs)):
    pose_count = round(batch_size * adaptive_ratio)
    ratio_used = adaptive_ratio
    probs_used = pose_probabilities.copy()

    pose_probs_gpu = torch.tensor(
        pose_probabilities, dtype=torch.float32, device=device
    )

    print(
        f"Epoch {epoch}: profile ratio={adaptive_ratio:.4f}, "
        f"edited faces/batch={pose_count}",
        flush=True
    )
    light_model.train()
    # large_model.eval()
    for itr in range(iterations_per_epoch_train):

        with torch.no_grad():
            # Generate batch of latent vectors
            noise = torch.randn(batch_size, z_dim_StyleGAN, device=device)
            # generate w from noise(z)
            w = StyleGAN_mapping(z=noise, c=None, truncation_psi=1.0).detach()

            # Experiment D: sample all four yaw bins adaptively.
            if pose_count > 0:
                w[-pose_count:] = sample_pose_latents_d(pose_count)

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
            smoke_errors = evaluate_pose_probe_c()

            _, next_probs, next_ratio = update_sampler_d(
                smoke_errors,
                pose_error_ema,
                pose_probabilities,
                adaptive_ratio
            )

            assert np.all(np.isfinite(next_probs))
            assert abs(next_probs.sum() - 1) < 1e-6
            assert 0.02 <= next_ratio <= 0.10

            print(
                "PROBE ERRORS:",
                np.round(smoke_errors, 5).tolist(),
                flush=True
            )
            print(
                "NEXT POSE PROBABILITIES:",
                np.round(next_probs, 4).tolist(),
                flush=True
            )
            print(
                "NEXT POSE RATIO:",
                round(next_ratio, 4),
                flush=True
            )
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

    # Update both adaptive mechanisms after the epoch.
    pose_errors = evaluate_pose_probe_c()

    pose_error_ema, pose_probabilities, adaptive_ratio = (
        update_sampler_d(
            pose_errors,
            pose_error_ema,
            pose_probabilities,
            adaptive_ratio
        )
    )

    print(
        f"Epoch {epoch} pose errors: "
        f"{np.round(pose_errors, 5).tolist()}",
        flush=True
    )
    print(
        "Next pose probabilities:",
        np.round(pose_probabilities, 4).tolist(),
        flush=True
    )
    print(
        f"Next pose ratio: {adaptive_ratio:.4f}",
        flush=True
    )

    adaptation_file = Path(results_path) / "pose_adaptation.csv"

    with open(adaptation_file, "a", newline="") as f:
        writer = csv.writer(f)

        if f.tell() == 0:
            writer.writerow([
                "epoch", "error_0", "error_1",
                "error_2", "error_3",
                "ratio_used", "ratio_next",
                "p0_used", "p1_used", "p2_used", "p3_used",
                "p0_next", "p1_next", "p2_next", "p3_next"
            ])

        writer.writerow([
            epoch,
            *pose_errors.tolist(),
            ratio_used,
            adaptive_ratio,
            *probs_used.tolist(),
            *pose_probabilities.tolist()
        ])

    checkpoint = {
        "epoch": epoch,
        "model": light_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "adaptive_pose_ratio": float(adaptive_ratio),
        "pose_error_ema": pose_error_ema.tolist(),
        "pose_probabilities": pose_probabilities.tolist(),
    }

    temp_path = checkpoint_path + ".tmp"
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, checkpoint_path)

    print(f"Saved resumable checkpoint for epoch {epoch}")
