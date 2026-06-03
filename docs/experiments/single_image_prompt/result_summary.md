# Single Image Prompt Experiment Results

This page records the repository-image validation results for the single-image prompt segmentation module. It intentionally keeps only text summaries and output paths so the PR does not include binary artifacts.

## Image Encoder output

From `notebooks/images/truck.jpg` with the SAM 2.1 Hiera Tiny checkpoint:

- `image_embed`: `[1, 256, 64, 64]`
- `high_res_feats[0]`: `[1, 32, 256, 256]`
- `high_res_feats[1]`: `[1, 64, 128, 128]`
- Device used in this run: `cpu`

## truck.jpg experiment

Generated run output directory: `outputs/single_image_prompt_truck/truck/`

| Object | Prompt type | Score | Observation |
| --- | --- | ---: | --- |
| `truck_whole` | box [90, 260, 1700, 850] | 0.987166 | box prompt captures the full visible truck body with a high score. |
| `front_wheel` | point [[1480, 720, 1]] | 0.953972 | single positive point selects the front wheel region rather than the whole truck. |
| `rear_wheel` | point [[580, 760, 1]] | 0.854569 | single positive point selects the rear wheel region; score is lower than the larger box target but still usable. |

## cars.jpg experiment

Generated run output directory: `outputs/single_image_prompt_cars/cars/`

| Object | Prompt type | Score | Observation |
| --- | --- | ---: | --- |
| `left_car` | box [220, 430, 1320, 1220] | 0.967454 | box prompt separates the left car from the nearby similar right car. |
| `right_car` | box [1320, 220, 2230, 1450] | 0.982572 | box prompt selects the visible right-side car region, including the image-edge truncation. |
| `left_headlight_or_front_part` | point [[320, 740, 1]] | 0.903629 | single point prompt selects a small local front/headlight part, showing prompt granularity can change the target mask. |

## Generated output locations

- Truck run summary: `outputs/single_image_prompt_truck/truck/summary.json`
- Cars run summary: `outputs/single_image_prompt_cars/cars/summary.json`
