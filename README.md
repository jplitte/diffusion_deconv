# RNA_diffusion_deconv

Diffusion-kernel-aware decontamination & deconvolution for spatial transcriptomics.
- CPU *or* GPU execution (`--device cpu|cuda|auto`)
- Generalized **category** calling (species, genotype, region, etc.)
- Pluggable cell typing (e.g., external `gene_info` package)
- Upfront xenograft QC for grid-vs-cell raw inputs before deconvolution

## install
```bash
pip install -e .
```

## upfront qc
Default config-first usage:
```bash
rna-deconv upfront-qc --settings configs/pipeline_example.yml
```

CLI overrides are supported when needed:
```bash
rna-deconv upfront-qc \
  --settings configs/pipeline_example.yml \
  --grid /remote/EXP01_grid_binned_10um_raw.h5ad \
  --cell /remote/EXP01_cell_binned_raw.h5ad \
  --grid-lib /remote/EXP01_grid_binned_10um_raw.effective_lib_sizes.txt \
  --cell-lib /remote/EXP01_cell_binned_raw.effective_lib_sizes.txt \
  --manifest /remote/pipeline-manifest.json \
  --outdir qc_out \
  --mixed-low 0.1 \
  --mixed-high 0.9 \
  --min-umi 50 \
  --human-patterns "human,hg,grch,ensg" \
  --pig-patterns "pig,sus,ssc,sscrofa,enssscg" \
  --backed
```

Outputs are written under `outdir`:
- `qc_report.md`
- `qc_metrics.json`
- `qc_warnings.txt`
- `qc_settings_resolved.yml`
- optional `plots/*.png`

Exit codes:
- `0` no FAIL conditions
- `2` one or more FAIL conditions
- `1` runtime/configuration error

## spatial qc
Two passes for coordinate/image/contour alignment:
- pass 1: coordinate overlay QC (obs coords over H&E and contours)
- pass 2: contour consistency QC (nearest-contour distance/bbox/axis checks)

Config-first usage:
```bash
rna-deconv spatial-qc --settings configs/pipeline_example.yml
```

CLI overrides:
```bash
rna-deconv spatial-qc \
  --settings configs/pipeline_example.yml \
  --h5ad /remote/EXP01_cell_binned_raw.h5ad \
  --image /remote/EXP01.ome.tiff \
  --nuclei-contours /remote/EXP01_nuclei_contour_coords.csv \
  --expanded-contours /remote/EXP01_Expanded_5um_cell_contour_coords.csv \
  --x-col pxl_col_in_fullres \
  --y-col pxl_row_in_fullres \
  --outdir spatial_qc_out \
  --max-dim 4000 \
  --sample-size 30000 \
  --analysis-sample-size 60000 \
  --seed 0
```

Outputs:
- `spatial_qc_summary.json`
- `spatial_qc_warnings.txt`
- `spatial_qc_report.md`
- `spatial_qc_settings_resolved.yml`
- `plots/pass1_coordinate_overlay.png`
- `plots/pass2_*_distance_hist.png`

Path resolution from settings:
- Relative input files resolve against `spatial_qc.inputs.data_dir` (fallback: `paths.spatial_data_root`, then `paths.qc_data_root`).
- Relative QC input files resolve against `qc.inputs.data_dir` (fallback: `paths.qc_data_root`).
- Relative `outdir` values resolve against `paths.output_root` when provided.
