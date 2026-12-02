#!/bin/bash
# EC2 "User data" script (Amazon Linux 2023). Paste into:
#   Launch instance -> Advanced details -> User data
# It installs Docker, clones the repo and starts the API + dashboard.
set -euxo pipefail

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
docker compose up -d --build
