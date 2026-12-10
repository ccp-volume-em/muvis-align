# Parameters hierarchy

A project file holds the four sections of the project template (`src/muvis_align/ui/project_template.yaml`), as
saved by the plugin and run by `run.py`. Settings without a template entry stay in the section they belong to
(warned about in the RO-Crate, but kept). See `docs/pipeline.md`.

- input_output
  - input_path, output_path, overwrite
  - source_position_x/y/z, source_scale_x/y/z, source_rotation, normalise_rotated_positions
  - registration_dimension, channels_table, preview_scale
- pre_processing
  - scale, flatfield_quantiles, normalisation, gaussian_sigma
- registration
  - operation (register / fuse / merge / convert)
  - pairing, method, transform_type, normalisation, gaussian_sigma, max_keypoints, inlier_threshold_factor,
    max_trials, ransac_iterations, channel, split_binning, overlap_margin, n_parallel_pairwise_regs,
    groupwise_resolution_method
  - post_registration_quality_threshold
  - metrics (Python API only, not in the template)
- fusion
  - method, spacing, block_size, format (ome.zarr | ome.tiff), ome_version, license
