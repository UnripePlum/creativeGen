# Stripe fruit pictures — code for reproduction

Pipeline: SDXL base makes a fruit photo from a prompt and a seed; the code mixes the opposite colour of the fruit
into the photo; a module trained by the team on SD2 base draws the photo as vertical strokes.
Only `stabilityai/stable-diffusion-xl-base-1.0` and `Manojb/stable-diffusion-2-base` are loaded
(`src/shadowgen/models/registry.py`). Requirements: Linux, one NVIDIA GPU with 20 GB.
All commands run from this directory.

```bash
# 1. Install and download the two models
bash scripts/bootstrap.sh && source scripts/env.sh

# 2. Training data (used for fine-tuning only)
#    FFHQ: the first 2,000 photos of one shard of the 256 px copy; Fruits-360: 60 photos of each listed class
uv run --frozen python scripts/ffhq_fetch.py --exp configs/stripes/ffhq.yaml
uv run --frozen python scripts/fruits360_fetch.py --exp configs/stripes/fruits360.yaml

# 3. Train the module: stage 1 (about 2 h 12 min), stage 2 (about 59 min)
uv run --frozen python scripts/barpix_train.py --exp configs/stripes/wavepix_final.yaml
uv run --frozen python scripts/barpix_train.py --exp configs/stripes/wavepix_fruit.yaml

# 4. Fruit photos (apple, banana, pear; also orange and lemon for step 7), seeds 0-3
uv run --frozen python scripts/stripe_faces.py --exp configs/stripes/fruits_r2.yaml
uv run --frozen python scripts/stripe_faces.py --exp configs/stripes/fruits_r3.yaml
uv run --frozen python scripts/stripe_faces.py --exp configs/stripes/fruits_r5.yaml

# 5. Stroke pictures, module seeds 0 and 1
uv run --frozen python scripts/barpix_sample.py --exp configs/stripes/wavepix_fruit.yaml \
  'experiment.apply.only=[red_apple_s0,red_apple_s1,red_apple_s2,red_apple_s3,banana_s0,banana_s1,banana_s2,banana_s3,pear_magenta_s0,pear_magenta_s1,pear_magenta_s2,pear_magenta_s3]'

# 6. Figure 3, left: the same pear drawn with the stage-1 checkpoint
uv run --frozen python scripts/barpix_sample.py --exp configs/stripes/wavepix_fruit.yaml \
  experiment.output_subdir=stripes/wavepix_final experiment.apply.output_subdir=stripes/fig3_stage1 \
  'experiment.apply.only=[pear_magenta_s2]'

# 7. Table in write-up 2.4: draws apple, pear, banana, orange and lemon (photo seeds 0-3, module seeds 0 and 1)
#    with both checkpoints, then prints the share of each fruit that shows its own colour
bash scripts/colour_table.sh

# 8. Figure 3, bottom: the same area (480, 552, 680, 752) of both pears from steps 5 and 6, enlarged 3 times
uv run --frozen python scripts/fig3_crop.py --exp configs/stripes/wavepix_fruit.yaml
```

The two trained checkpoints are included (`outputs/stripes/wavepix_final/checkpoint.safetensors`, stage 1;
`outputs/stripes/wavepix_fruit/checkpoint.safetensors`, stage 2). With them, steps 2 and 3 can be skipped: steps 4
and 5 make the pictures. Running step 3 overwrites them.

Pictures are written to `outputs/stripes/wavepix_apply_*/<name>/s<seed>.png`; every run is recorded in
`outputs/manifest.jsonl`. Tests: `uv run --frozen python -m pytest tests`.
Datasets, models, papers and libraries: `research/01-citation-ledger.md`.
