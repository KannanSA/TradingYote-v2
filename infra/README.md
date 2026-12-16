# Deferred cloud deployment

Only local builds and static configuration checks have been completed. These steps create billable resources. They are separate from ./setup.sh and ./yote.

The default topology uses an isolated VPC, a C3 VM in Tokyo, private subnet access from Cloud Run, [Cloud Run IAP](https://cloud.google.com/run/docs/securing/identity-aware-proxy-cloud-run), a private authenticated relay, GCS model and tick buckets, Secret Manager, a BigQuery logging sink and managed Prometheus alerts. The VM uses an ephemeral external IP for outbound access. Only the Cloud Run subnet is allowed to reach TCP 8787. The WebSocket relay uses a shared bearer token over the private VPC. Use transport encryption for stronger isolation. The VM is paper-only. No exchange secrets are populated or granted to the runtime.

## Offline checks from the repository root

```sh
terraform -chdir=infra/terraform init -backend=false
terraform -chdir=infra/terraform validate
docker compose -f infra/compose.yaml config -q
kubectl kustomize infra/k8s
```

The Kubernetes alternative assumes local images named tradingyote-engine:local and tradingyote-dashboard:local in the node image store. It binds to pod loopback for port forwarding. No cluster is required for Compose.

## Future rollout

Use a billed organization project with artifact, network, IAM, Secret Manager and IAP administration access. Confirm availability and quotas for the selected zone and machine type and configure protected Terraform state before applying. Tier 1 egress is opt-in with a supported machine shape. The startup script isolates logical CPU 2 at boot and pins the engine container to that CPU. The installer reboots the VM once.

```sh
export PROJECT="$(gcloud config get-value project)"
export OPERATOR="$(gcloud config get-value account)"
export REGION=asia-northeast1
export TAG="$(date -u +%Y%m%d%H%M%S)"
gcloud auth application-default login
infra/bootstrap.sh
gcloud auth configure-docker "$REGION-docker.pkg.dev"
for target in engine dashboard; do
  docker buildx build --platform linux/amd64 --target "$target" -f infra/Dockerfile \
    -t "$REGION-docker.pkg.dev/$PROJECT/tradingyote/$target:$TAG" --push .
done
export TF_VAR_project="$PROJECT" TF_VAR_region="$REGION" TF_VAR_operator="$OPERATOR" TF_VAR_tag="$TAG"
terraform -chdir=infra/terraform init
terraform -chdir=infra/terraform plan -out=deployment.tfplan
terraform -chdir=infra/terraform apply deployment.tfplan
terraform -chdir=infra/terraform output -raw dashboard_url
```

Validate the operator identity, private relay, first boot, signed-out denial, log sink, site metrics and monitoring notifications in a staging project. Supply notification channel IDs via `TF_VAR_notification_channels`. The default policy opens incidents without an external recipient. Monitor disk usage and set retention on local recordings before sustained collection. A stopped engine requires investigation and manual restart. The VM recording job currently takes hourly compressed snapshots of the session, which can overlap. Deduplicate by file and receipt time before replay.

To wind down, export required records, empty versioned buckets and the tradingyote dataset deliberately, and run `terraform -chdir=infra/terraform destroy` with the same variables. The bootstrap registry, relay secret and API enablement are outside Terraform. Review and retire those separately if unused.
