# Deploying to AWS (EC2 + Docker Compose)

The API and the dashboard run as two containers on one small EC2 server.

```
Internet ──► :8501  Streamlit dashboard ──► :8000  FastAPI  (same EC2 instance, Docker network)
```

## 1. Launch the server

1. AWS Console → **EC2** → **Launch instance**
2. **Name:** `ab-testing-app`
3. **AMI:** Amazon Linux 2023 (free-tier eligible)
4. **Instance type:** `t3.small` (2 GB RAM). `t2.micro`/`t3.micro` works but the Docker build is slow on 1 GB.
5. **Key pair:** create or reuse one (download the `.pem` - never commit it)
6. **Network settings → Edit → Security group rules:**

   | Type | Port | Source |
   |---|---|---|
   | SSH | 22 | **My IP** |
   | Custom TCP | 8501 | 0.0.0.0/0 (dashboard) |
   | Custom TCP | 8000 | 0.0.0.0/0 (API docs - or My IP only) |

7. **Advanced details → User data:** paste the contents of [`user_data.sh`](user_data.sh)
8. **Launch**. Wait ~5 minutes for the build to finish.

## 2. Open it

* Dashboard: `http://<EC2-public-IPv4>:8501`
* API docs:  `http://<EC2-public-IPv4>:8000/docs`

## 3. Check / update (via SSH)

```bash
ssh -i your-key.pem ec2-user@<EC2-public-IPv4>
cd AB-Testing-Experimentation
docker compose ps                 # both containers should be "running" / "healthy"
docker compose logs -f api        # live logs

# deploy a new version after pushing to GitHub
git pull && docker build -t ab-testing:latest . && docker compose up -d
```

If you skipped User data, run the same commands from `user_data.sh` by hand (with `sudo`).

## 4. Keep costs down

* **Stop** the instance when you're not demoing it (EC2 → Instance state → Stop). The public IP changes on restart
  unless you attach an **Elastic IP** (free while attached to a running instance).
* Set a **billing alarm** (Billing → Budgets) at e.g. $5.

## Optional upgrades

* **HTTPS + domain:** put the app behind an Application Load Balancer with an ACM certificate, or use Caddy/Nginx.
* **Container registry:** push the image to **Amazon ECR** from GitHub Actions and pull it on EC2 / run it on
  **ECS Fargate** or **App Runner** - no server to manage.
