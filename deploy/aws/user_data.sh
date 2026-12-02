#!/bin/bash
# EC2 "User data" script (Amazon Linux 2023). Paste into:
#   Launch instance -> Advanced details -> User data
# It installs Docker, clones the repo and starts the API + dashboard.
set -euxo pipefail

# 2 GB swap so the build doesn't run out of memory on small (1 GB) instances
fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab

dnf update -y
dnf install -y docker git
systemctl enable --now docker
usermod -aG docker ec2-user

# Docker Compose v2 plugin
mkdir -p /usr/local/lib/docker/cli-plugins
curl -sSL "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-$(uname -m)" \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
chmod +x /usr/local/lib/docker/cli-plugins/docker-compose

cd /home/ec2-user
git clone https://github.com/Ugoddy/AB-Testing-Experimentation.git
chown -R ec2-user:ec2-user AB-Testing-Experimentation
cd AB-Testing-Experimentation
# Amazon Linux's Docker has no buildx, which `docker compose --build` needs,
# so build the image with plain `docker build`, then start both services.
docker build -t ab-testing:latest .
docker compose up -d
