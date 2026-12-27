#!/usr/bin/env bash
# Resumable batch runner for Exp 1 (sparsity), Exp 2 (ablation), and Exp 3 (custom New Data).
# Skips any run that already has a metrics.json file so it can be restarted safely in tmux.
set -euo pipefail

run_if_missing() {
  local cfg="$1"
  local dtype="$2"
  local sdir="$3"
  local nviews="$4"
  local outdir="$5"
  local extra_args="${6:-}"

  if [ -f "${outdir}/metrics.json" ]; then
    echo "[SKIP] Already completed: ${outdir}"
    return 0
  fi
  echo ">>> Running ${outdir} ..."
  # shellcheck disable=SC2086
  python -m src.train_gs \
    --config "${cfg}" \
    --dataset_type "${dtype}" \
    --scene_dir "${sdir}" \
    --n_views "${nviews}" \
    --output_dir "${outdir}" \
    ${extra_args}
}

reuse_or_run() {
  local src_dir="$1"
  local dst_dir="$2"
  shift 2
  if [ -f "${dst_dir}/metrics.json" ]; then
    echo "[SKIP] Already completed: ${dst_dir}"
    return 0
  fi
  if [ -f "${src_dir}/metrics.json" ]; then
    echo "[REUSE] Linking ${src_dir} -> ${dst_dir}"
    mkdir -p "$(dirname "${dst_dir}")"
    cp -r "${src_dir}" "${dst_dir}"
    return 0
  fi
  run_if_missing "$@"
}

PUBLIC_SCENES=(
  "blender:data/nerf_synthetic/lego:lego"
  "blender:data/nerf_synthetic/chair:chair"
  "llff:data/llff/fern:fern"
  "llff:data/llff/horns:horns"
  "llff:data/llff/room:room"
)

echo "============================================================"
echo "EXP 1: Sparsity Scaling (6 / 9 / 12 views + Dense Upper Bound)"
echo "============================================================"
for entry in "${PUBLIC_SCENES[@]}"; do
  IFS=":" read -r dtype sdir sname <<< "${entry}"
  if [ ! -d "${sdir}" ]; then
    echo "[WARN] Missing scene ${sdir}, skipping."
    continue
  fi
  for v in 6 9 12; do
    run_if_missing "configs/b0_vanilla.yaml" "${dtype}" "${sdir}" "${v}" "outputs/exp1_sparse/${sname}/b0_vanilla_v${v}"
    run_if_missing "configs/ours_full.yaml"  "${dtype}" "${sdir}" "${v}" "outputs/exp1_sparse/${sname}/ours_full_v${v}"
  done
  # Dense upper bound (n_views=0 uses all training images)
  run_if_missing "configs/b0_vanilla.yaml" "${dtype}" "${sdir}" "0" "outputs/exp1_sparse/${sname}/b0_vanilla_dense"
done

echo "============================================================"
echo "EXP 2: Component Ablation (fixed 9 views across all public scenes)"
echo "============================================================"
for entry in "${PUBLIC_SCENES[@]}"; do
  IFS=":" read -r dtype sdir sname <<< "${entry}"
  if [ ! -d "${sdir}" ]; then
    continue
  fi
  reuse_or_run "outputs/exp1_sparse/${sname}/b0_vanilla_v9" "outputs/exp2_ablation/${sname}/b0_vanilla_v9" \
    "configs/b0_vanilla.yaml" "${dtype}" "${sdir}" "9" "outputs/exp2_ablation/${sname}/b0_vanilla_v9"
  run_if_missing "configs/b1_naive_l1.yaml" "${dtype}" "${sdir}" "9" "outputs/exp2_ablation/${sname}/b1_naive_l1_v9"
  run_if_missing "configs/a1_pearson.yaml"  "${dtype}" "${sdir}" "9" "outputs/exp2_ablation/${sname}/a1_pearson_v9"
  run_if_missing "configs/a2_smooth.yaml"   "${dtype}" "${sdir}" "9" "outputs/exp2_ablation/${sname}/a2_smooth_v9"
  reuse_or_run "outputs/exp1_sparse/${sname}/ours_full_v9" "outputs/exp2_ablation/${sname}/ours_full_v9" \
    "configs/ours_full.yaml" "${dtype}" "${sdir}" "9" "outputs/exp2_ablation/${sname}/ours_full_v9"
done

echo "============================================================"
echo "EXP 3: Self-Captured Custom Scenes (auto-discovered under data/custom/)"
echo "============================================================"
for sp in data/custom/*/splits.json; do
  [ -e "${sp}" ] || continue
  sdir="$(dirname "${sp}")"
  sname="$(basename "${sdir}")"
  run_if_missing "configs/b0_vanilla.yaml" "colmap" "${sdir}" "0" \
    "outputs/exp3_custom/${sname}/b0_vanilla_sparse10" "--split_name train_sparse_10"
  run_if_missing "configs/ours_full.yaml" "colmap" "${sdir}" "0" \
    "outputs/exp3_custom/${sname}/ours_full_sparse10" "--split_name train_sparse_10"
  run_if_missing "configs/b0_vanilla.yaml" "colmap" "${sdir}" "0" \
    "outputs/exp3_custom/${sname}/b0_vanilla_dense" "--split_name train_dense"
done

echo "============================================================"
echo "Generating summary CSV, LaTeX/MD tables, and qualitative figures ..."
echo "============================================================"
python scripts/make_figures_and_tables.py --outputs_dir outputs
echo "[ALL DONE] Check outputs/tables/ and outputs/figures/"
