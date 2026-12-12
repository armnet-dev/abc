#!/usr/bin/env bash
set -euo pipefail
repo=armnet/abc_yam_stack_red_on_green_sim_scripted_v1
revision=ff355a22cba18dc5c5badc92b744122d70047610
dataset=${1:?path to downloaded dataset}
job=stack_h16
test -f "$dataset/meta/info.json"
shift
python train_bc.py "$@" \
  --dataset.repo_id="$repo" --dataset.revision="$revision" \
  --dataset.root="$dataset" --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true --dataset.use_imagenet_stats=true  \
  --policy.type=actuator_diffusion --policy.device=cuda --policy.use_amp=true \
  --policy.horizon=16 --policy.n_obs_steps=2 --policy.n_action_steps=8 \
  --policy.drop_n_last_frames=7 --policy.vision_backbone=resnet18 \
  --policy.pretrained_backbone_weights=ResNet18_Weights.IMAGENET1K_V1 \
  --policy.use_group_norm=false --policy.use_separate_rgb_encoder_per_camera=true \
  --policy.resize_shape='[168,224]' --policy.crop_ratio=0.9 \
  --policy.down_dims='[256,512,1024]' --policy.noise_scheduler_type=DDIM \
  --policy.num_train_timesteps=100 --policy.num_inference_steps=10 \
  --policy.clip_sample=true --policy.clip_sample_range=1.0 --policy.push_to_hub=false \
  --output_dir="outputs/$job" --job_name="$job" --seed=1000 \
  --batch_size=32 --num_workers=12 --steps=6000 --save_freq=2000 \
  --log_freq=25 --eval_freq=-1 --wandb.enable=false
