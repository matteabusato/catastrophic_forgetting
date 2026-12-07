# Ash & Adams warm-start reproduction

`replicate_figure1.py` runs the two-stage CIFAR-10 ResNet-18 experiment from
Figure 1 of Ash and Adams, *On Warm-Starting Neural Network Training*.

The fixed protocol is encoded in the script: a random one-third holdout from
the CIFAR-10 training set, equal halves of the remaining fit split, 350 epochs
on the first half followed by 350 epochs on all fit data, and a cold-started
full-data comparison for 700 epochs. It uses batch size 128, Adam at 0.001,
zero weight decay, cross-entropy, channel normalization to mean/std 0.5, and no
augmentation or learning-rate schedule. Adam state is reset between the two
warm-start stages. Five seeds (0–4) are run with paired data splits.

The model, preprocessing, and defaults follow the authors' released PyTorch
implementation. The paper's Figure 1 caption does not identify its optimizer;
Adam is used here because it is the released implementation's default. The
paper also does not publish random seeds. Those choices are recorded to make
this reproduction repeatable.

Run from the repository root after installing compatible PyTorch and
torchvision builds:

```bash
python warm_start/replicate_figure1.py
```

The CIFAR-10 training archive is downloaded under `warm_start/data` by default.
Set `CIFAR10_ROOT` to use another data location. The script writes per-seed
curves and checkpoints, `summary_by_seed.csv`, and (when matplotlib is
installed) `figure1_replication.png` under `warm_start/outputs`.
Regenerate the plot from existing curves without rerunning training with
`python warm_start/replicate_figure1.py --plot-only`. In this plot, the cold
700-epoch trajectory is shifted to start at epoch 350, while the displayed
x-axis ends at epoch 700. The remaining shifted cold trajectory lies beyond
the displayed range.

To make the same multi-seed plot with the saved LR-rewarming curves included,
run:

```bash
python warm_start/replicate_figure1.py --plot-only --include-lr-rewarm
```

This writes `warm_start/outputs/figure1_replication_with_lr_rewarm.png` and
requires `outputs/seed_XX/lr_rewarm/curves.csv` for all five seeds. The plot
shows the full rewarming continuation at epochs 351–1050 and the learning-rate
schedule, including the baseline rate during the first 350 epochs.
The warm full-fit curve shows the five-seed average through epoch 700. The
dashed dark-blue line shows seed 0's continuation from epoch 700, with epochs
701–1050 loaded from `outputs/long_run/seed_00/warm_start/curves.csv`.

## Synthetic class-Gaussian CIFAR experiment

`run_gaussian_clone_experiment.py` uses the original Figure 1 ResNet-18 and
schedule: warm start trains for 350 epochs on half of the fit data and then
350 on the full fit data; cold start trains for 700 epochs on the full fit
data. For each seed, it fits class-conditional Gaussian statistics using
only that seed's CIFAR fit split, then creates fresh synthetic fit and
synthetic held-out samples. Each class mean is matched and its covariance is
approximated with randomized rank-128 PCA plus a diagonal residual. Generated
pixels are not clipped, so clipping does not distort those moments.

Every epoch logs training metrics and evaluates on both the fresh synthetic
held-out set and the untouched real held-out CIFAR split. It also saves the
Gaussian generator statistics, run configuration, checkpoints, and endpoint
summary under `warm_start/outputs/synthetic_gaussian/seed_XX/`.

Submit seed 0 from the repository root with:

```bash
sbatch warm_start/run_gaussian_clone_izar.sh
```

Repeat with seeds 1–4 by setting `SEED`. The plotter can show one seed or
aggregate multiple seeds with mean and standard-deviation bands:

```bash
python warm_start/plot_gaussian_clone_experiment.py --seeds 0
python warm_start/plot_gaussian_clone_experiment.py --seeds 0 1 2 3 4
```

The synthetic held-out evaluation measures generalization within the fitted
Gaussian mixture; the real held-out evaluation measures transfer from the
Gaussian clone back to CIFAR-10 images.

Inspect the fitted generator for one seed with:

```bash
python warm_start/plot_gaussian_generator_stats.py --seed 0
```

This saves a 10-class mean-image grid and a 10-panel reconstructed covariance
matrix figure under `warm_start/outputs/synthetic_gaussian/seed_00/diagnostics/`.
The covariance matrices are reconstructed from the saved low-rank PCA basis,
eigenvalues, and diagonal residual, and use one shared color scale for
comparison across classes.

## Cross-domain and CIFAR class-pair follow-ups

Status recorded 2026-12-03; see `EXPERIMENT_LOG.md` for the run-by-run record.

The original ResNet-18 two-class CIFAR comparison has been completed for
airplane versus automobile (class IDs 0 and 1), with five seeds. Its corrected
held-out plot showed little warm/cold separation by the end of training. The
runner now accepts any two CIFAR-10 class IDs, remaps them to output labels 0
and 1, and records class IDs/names in `run_config.json`. Three follow-up pairs
have been submitted for seeds 0–4: cat/dog (3/5), automobile/truck (1/9), and
airplane/frog (0/6). Outputs are separated under
`warm_start/outputs/resnet18_cifar2_<pair>/seed_XX/`.

Five corrected MNIST jobs were submitted under
`warm_start/outputs/resnet18_mnist_fixed/seed_XX/`. They use the same
350-half + 350-full warm schedule versus 700-full cold schedule, stratified
training/held-out data, and official MNIST test metrics at final checkpoints.
The last reported state had these jobs running; check `sacct` for current
completion before plotting.

An earlier five-seed MNIST batch completed, but its per-epoch evaluation
loader used the full training set rather than the reserved held-out indices.
Its training curves are valid; its plotted evaluation curves are not
generalization metrics. The final official test metrics were saved and still
need a numerical summary. Use the dedicated official-test endpoint plotter;
it reads only the final official test metrics in each seed's `summary.json`:

```bash
source .venv/bin/activate
python warm_start/plot_legacy_mnist_official_test.py \
  --input-dir warm_start/outputs/resnet18_mnist \
  --seeds 0 1 2 3 4
```

It writes paired seed points, mean ± standard deviation, per-seed metrics,
and warm-minus-cold differences under
`warm_start/outputs/resnet18_mnist/official_test_plot/`.

The WikiText-2 decoder experiment is implemented. The legacy S3 download
returned 403, so the downloader now uses a pinned Salesforce Hugging Face
Parquet revision. Izar confirmed the HF file URL redirects successfully to a
200 response. The downloader requires `pyarrow`. The user has since reported
that the WikiText run completed and identified its curves under
`outputs/wikitext2_pilot_hf/seed_00/seed_00/`; the plot remains to be generated.
The pilot used 600 updates and evaluated every 250 updates, so the plotted
curves have very few points. Its warm schedule was 200 updates on half the
training windows followed by 400 on all windows; the cold arm had 600 full-data
updates. For the next run, use 800 total updates with a 400/400 warm split,
800 cold full-data updates, and validation every 50 updates. The runner now
accepts `HALF_DATA_UPDATES` through the Slurm wrapper. Set `OUTPUT_DIR` to the
run root; the runner appends `seed_XX` automatically.

In that earlier queue snapshot, corrected MNIST jobs `3273325`–`3273329` were
running, and the 15 new natural-image CIFAR class-pair jobs `3273976`–`3273990`
were pending for Priority. The user has since reported that the corrected
MNIST batch completed. These are historical scheduler states, not live
queries. The user has also shared the full-covariance Gaussian plot, which
shows saturated training and synthetic held-out accuracy with no visible
accuracy gap; corrected MNIST is reported to behave similarly.

### Plotting the newly completed experiments

On Izar, locate the WikiText output root, then run the existing full-Gaussian
and corrected-MNIST plotters plus the WikiText plotter:

```bash
find warm_start/outputs -type f \( -name curves.csv -o -name summary.json \) \
  | grep -E 'cifar2_full_gaussian|wikitext|resnet18_mnist_fixed'

python warm_start/plot_cifar2_full_gaussian.py \
  --input-dir warm_start/outputs/cifar2_full_gaussian \
  --seeds 0 1 2 3 4

python warm_start/plot_resnet18_crossdomain.py \
  --task mnist --evaluation-kind heldout --seeds 0 1 2 3 4 \
  --input-dir warm_start/outputs/resnet18_mnist_fixed

# The runner wrote one extra seed_00 level because OUTPUT_DIR already ended in seed_00.
python warm_start/plot_wikitext2.py \
  --input-dir warm_start/outputs/wikitext2_pilot_hf/seed_00 \
  --seeds 0 \
  --output-dir warm_start/outputs/wikitext2_pilot_hf/multiseed_plot
```

The WikiText plotter aligns the cold curve at the warm half-data transition,
plots validation cross-entropy/perplexity/token accuracy, and writes final
validation/train/test summaries by seed. It discovers completed seed
directories automatically unless `--seeds` is supplied.

The airplane/automobile full-covariance Gaussian run saturates accuracy and
shows no visible accuracy generalization gap, as does corrected MNIST. The
next planned Gaussian experiment is cat versus dog (CIFAR-10 IDs 3 and 5),
using training-split-only empirical means and full covariances, fixed
synthetic train/held-out sets, and the same five-seed ResNet-18 warm/cold
schedule. The Gaussian generator and trainer support that pair and write to
the separate `outputs/cifar2_cat_dog_full_gaussian/` directory. The plotter
reads class names from `data/generator_config.json` for the figure title.

The controlled binary synthetic teacher/student experiment remains a later
study. It is distinct from the CIFAR class-Gaussian clone. The two-class
full-covariance CIFAR Gaussian generator preparation job completed, but no
training results for that experiment have been confirmed.

## Simple models on two CIFAR-10 classes

Two standalone experiments are implemented for two CIFAR-10 classes: a linear
two-logit perceptron and a three-layer MLP (512/256 ReLU hidden units). The
first five-seed run used airplane versus automobile (class IDs 0 and 1) and
completed successfully in jobs `3274007`–`3274016`. Each seed uses the same
stratified fit/held-out split for both models. Warm training runs 350 epochs
on half the fit data and then 350 on all fit data; cold training runs 350
epochs on all fit data. The warm arm therefore sees twice the training
epochs/examples, which should be made explicit when interpreting the results.

Outputs are separated under `warm_start/outputs/cifar2_perceptron/` and
`warm_start/outputs/cifar2_three_layer_mlp/`, each by class pair and seed.
The cat/dog results motivate testing the same simple architectures on
previously untested pairs. Airplane/automobile, cat/dog, automobile/truck,
and airplane/frog have already been studied; exclude them from the new-pair
search. Of the 45 unordered CIFAR-10 pairs, 41 remain. The first screen uses
seed 0 for both architectures on every unseen pair, distributed across 20
Slurm array tasks. Each task runs two or three pairs and runs both models
sequentially. Confirm promising pairs with five seeds.

Submit the screen on Izar:

```bash
cd /home/busato/catastrophic_forgetting
git pull --rebase origin main
sbatch warm_start/run_cifar2_unseen_pair_screen_izar.sh
```

After the jobs finish, plot final held-out accuracy for each method and the
paired warm-minus-cold difference in final held-out accuracy:

```bash
source .venv/bin/activate
python warm_start/plot_cifar2_simple_pair_screen.py --seeds 0
```

The array wrapper creates 20 tasks (at most five running concurrently), each
with one GPU. The paired difference is `warm_start final held-out accuracy −
cold_start final held-out accuracy`; positive values favor warm-starting. The
plotter writes `unseen_pair_screen.png`, `summary_across_unseen_pairs.csv`, and
`warm_vs_cold_heldout_accuracy.csv` under
`warm_start/outputs/cifar2_simple_models/unseen_pair_screen/`.
To plot the completed cat/dog runs across five seeds on Izar:

```bash
cd /home/busato/catastrophic_forgetting
git pull --rebase origin main
source .venv/bin/activate
python warm_start/plot_cifar2_simple_models.py \
  --pair cat_dog \
  --seeds 0 1 2 3 4
```

The plotter writes training/held-out accuracy and cross-entropy curves with
seed-level variability shading, plus per-seed and across-seed CSV summaries,
under `warm_start/outputs/cifar2_simple_models/cat_dog/multiseed/`. Accuracy
axes are fixed to 0–1, and the cold-start curves are shifted to align their
350 epochs with the warm-start transition.

Next, inspect the distributions of cat/dog, automobile/truck, airplane/frog,
and airplane/automobile CIFAR images to look for properties associated with
the pair-specific generalization gaps. The CPU-only analysis script uses the
same stratified 2/3 fit and 1/3 held-out split as the ResNet runs, and computes
per-pixel means and variances from fit images only. It reports split
representativeness separately and never opens CIFAR-10's official test split.
Run it locally with live progress messages:

```bash
cd "/Users/matteabusato/Desktop/SPOC Lab/CatastrophicForgetting/catastrophic_forgetting"
mkdir -p warm_start/outputs/cifar_pair_distributions
set -o pipefail
python -u warm_start/analyze_cifar_pair_distributions.py \
  --data-root warm_start/data \
  --seeds 0 1 2 3 4 \
  2>&1 | tee warm_start/outputs/cifar_pair_distributions/run.log
```

It writes class and pair CSV summaries plus mean/pixel-standard-deviation and
pair-separation figures under `warm_start/outputs/cifar_pair_distributions/`.
It requires only NumPy and Matplotlib, downloads CIFAR-10 if not already cached,
and prints timestamped download and analysis progress.

To inspect the learned representations, `analyze_cifar_pair_features.py`
loads the original ResNet warm/cold final checkpoints for all four pairs and
seeds. It extracts 128-dimensional penultimate features for up to 500 images
per class in each split. Each PCA basis is fit on fit-split features only; the
held-out points are projected into that basis. The CSVs include centroid
separation, within-class spread, a nearest-fit-centroid held-out score, and
the checkpoint classifier's fit/held-out accuracy. Run one GPU analysis job
on Izar after the checkpoint files are present:

```bash
cd /home/busato/catastrophic_forgetting
git pull --rebase origin main
sbatch warm_start/analyze_cifar_pair_features_izar.sh
```

The figure is written per seed to
`warm_start/outputs/cifar_pair_feature_space/feature_pca_seed_XX.png`; the
seed-level and aggregate metric tables are saved alongside them. The earlier
airplane/automobile checkpoints are read from `resnet18_cifar2_fixed/`;
follow-up pair checkpoints are read from `resnet18_cifar2_<pair>/`.

The cat/dog simple-model runs use class IDs 3 and 5, with five seeds and the
same training protocol. The jobs have been submitted; once all ten finish,
the plotting command above aggregates them:

```bash
for seed in 0 1 2 3 4; do
  SEED="$seed" CLASS_A=3 CLASS_B=5 PAIR_NAME=cat_dog \
    sbatch warm_start/run_cifar2_perceptron_izar.sh
  SEED="$seed" CLASS_A=3 CLASS_B=5 PAIR_NAME=cat_dog \
    sbatch warm_start/run_cifar2_three_layer_mlp_izar.sh
done
```

## ELR re-warming continuations

Each variant starts from `outputs/seed_XX/warm_after_half.pt`, the saved
model after the first 350 half-data epochs. It then trains on that seed's
full-data fit split for 700 epochs with a fresh Adam state. The LR jumps from
the baseline `1e-3` to
`1e-2` at the transition and follows a cosine decay to `1e-3` over those 700
epochs. This one-shot schedule adapts the ELR re-warming idea to our longer
Ash–Adams run; it is not the exact cyclic schedule or 70+70 duration used in
the later paper.

`lr_rewarm` changes the LR only. `lr_rewarm_project` uses the same schedule
and, after every optimizer update, projects each convolutional and linear
weight tensor to its norm at that seed's random initialization. The latter tests
whether controlling norm growth helps the re-warmed LR continue to produce
feature changes. BatchNorm parameters and buffers are not projected.

Submit the jobs independently from the repository root:

```bash
sbatch warm_start/run_seed0_lr_rewarm_izar.sh
sbatch warm_start/run_seed0_lr_rewarm_project_izar.sh
```

They write separate `curves.csv` files and checkpoints under
`outputs/seed_00/lr_rewarm/` and `outputs/seed_00/lr_rewarm_project/`.
Intermediate model checkpoints are saved every 50 full-data epochs.
The Python runner also accepts `--seed`; use a seed-specific output directory
to run the same variant for other seeds. The five-seed array job is:

```bash
sbatch warm_start/run_lr_rewarm_array_izar.sh
```

After both jobs finish, make the combined seed-0 training/test accuracy figure
with:

```bash
python warm_start/plot_seed0_rewarming.py
```

The figure is saved as `warm_start/outputs/seed_00/seed0_warm_vs_warm_lr_vs_cold.png`.
It shows the shared 50%-data pretraining segment, then the warm baseline and
LR-scheduled continuations alongside the cold-start curve through epoch 700.

Submit to Izar from the repository root with:

```bash
sbatch warm_start/run_figure1_izar.sh
```

The job uses the repository-root `.venv` by default. Set `VENV` if the cluster
environment lives elsewhere.

## Long-run convergence and loss tracking

After the warm, cold, and LR-rewarmed endpoints exist for each seed, continue
the arms to a shared 3,500 full-data epochs. The warm baseline has completed
350 full-data epochs; cold and LR-rewarmed have completed 700:

```bash
python warm_start/continue_long_run.py \
    --seeds 0 1 2 3 4 \
    --target-full-data-epochs 3500
```

On Izar, submit the equivalent resumable job with:

```bash
sbatch warm_start/run_long_run_izar.sh
```

The runner records per-epoch training and held-out cross-entropy and accuracy,
plus the learning rate. It writes per-seed curves, endpoint summaries, and a
mean/std trajectory summary across the selected seeds. It saves resumable
checkpoints every 50 epochs under
`warm_start/outputs/long_run/`, including optimizer state. The LR-rewarmed arm
continues at its final `1e-3` learning rate; warm and cold arms also continue at
`1e-3`. See `EXPERIMENT_LOG.md` for study status and artifact prerequisites.

After the job completes, plot mean train/held-out accuracy and cross-entropy
across seeds, with standard-deviation bands, using:

```bash
python warm_start/plot_long_run.py
```

This merges the continuation curves with the earlier per-seed Figure 1 and
LR-rewarm logs under `warm_start/outputs/`, then plots the full histories. It
uses total training epoch on the x-axis, shows the warm-up boundary at epoch
350, repeats the x-axis on all four panels, and gives each curve its own first
available epoch. If earlier curve files are absent, the plot falls back to
the continuation history or endpoint summaries. The output is
`warm_start/outputs/long_run/long_run_metrics.png`.
The lines are thinner, training cross-entropy uses a fixed 0–1 y-axis, and all
trajectory panels end at epoch 3,500.

## Reduced-depth ResNet experiment

The self-contained `run_small_resnet_experiment.py` compares only warm and
cold starts for a CIFAR ResNet with one BasicBlock per stage (`[1,1,1,1]`),
keeping the existing channels and training recipe. Warm uses 350 epochs on
half the fit data and 350 on all fit data; cold uses 350 epochs on all fit
data. The script logs per-epoch train/held-out loss and accuracy, run
configuration, and endpoint summaries under `warm_start/outputs/small_resnet/`.

Submit seed 0 on Izar with:

```bash
sbatch warm_start/run_small_resnet_izar.sh
```

Run subsequent seeds one at a time by setting `SEED`:

```bash
SEED=1 sbatch warm_start/run_small_resnet_izar.sh
```

After the job completes, plot the training and held-out accuracy curves with:

```bash
python warm_start/plot_small_resnet.py
```

The plot is saved as
`warm_start/outputs/small_resnet/seed_00/accuracy_curves.png` by default.
The cold curve is shifted to begin at epoch 350 for phase alignment with the
warm arm's full-data phase; this is a plot alignment, not extra cold training.

## Architecture study: warm versus cold

These four separate entrypoints compare a three-layer tanh MLP, a wider ReLU
MLP, a plain convolutional network without skip connections, and a small
patch-based Vision Transformer. Each uses the same CIFAR-10 training-set
split, preprocessing, batch size, optimizer, and warm/cold schedule as the
reduced-ResNet experiment: 350 epochs on half the fit split then 350 on all of
it for warm start, versus 350 epochs on all fit data for cold start. The
reserved third of the CIFAR-10 training set is held out for evaluation; it is
not the official CIFAR-10 test set.

Each script records per-epoch training and held-out cross-entropy and accuracy,
learning rate, phase, and update counts in `curves.csv`; it also saves
`run_config.json`, final checkpoints, and `summary.json` with final fit/held-out
metrics and a flag showing whether the full fit split reached 100% training
accuracy. Outputs are grouped under
`warm_start/outputs/architecture_study/<model>/seed_XX/`.

Submit seed 0 jobs one at a time from the repository root:

```bash
sbatch warm_start/run_tanh_mlp_izar.sh
sbatch warm_start/run_wide_mlp_izar.sh
sbatch warm_start/run_plain_cnn_izar.sh
sbatch warm_start/run_tiny_vit_izar.sh
```

Set `SEED` for another seed, for example:

```bash
SEED=1 sbatch warm_start/run_tanh_mlp_izar.sh
```

After a run completes, plot its train and held-out accuracy and cross-entropy
from the saved `curves.csv` (activate the same environment with matplotlib):

```bash
python warm_start/plot_architecture_study.py --model three_layer_tanh_mlp --seed 0
```

Use `wide_relu_mlp`, `plain_cnn_no_skips`, or `tiny_vit_patch4` for the other
models. The plot is saved as
`warm_start/outputs/architecture_study/<model>/seed_XX/train_heldout_metrics.png`.
The cold curve is shifted to start at epoch 350 to align with the warm
full-data phase; this is a display alignment, not extra cold training. The
held-out curves use the reserved third of the CIFAR-10 training set, not the
official CIFAR-10 test set.

The wide ReLU MLP replaces the raw-pixel linear-softmax candidate because the
requested comparison should have enough capacity to fit the training split.
Model capacity alone does not guarantee fitting within the fixed schedule;
check `fit_reached_100_percent` in both endpoint summaries before treating a
run as a matched-fit comparison. See `EXPERIMENT_LOG.md` for the rationale
and current implementation status.

## Extended warm phase for the tanh and wide ReLU MLPs

To check whether the MLPs' held-out accuracy gap changes after a longer warm
phase, dedicated scripts rerun the three-layer tanh MLP and wide ReLU MLP with
700 epochs on half the fit split, followed by 700 epochs on the full fit split.
The cold control gets 700 full-fit epochs. All other data, preprocessing,
optimizer, learning rate, batch size, and metric logging remain the same.
Seeds 0–4 can be submitted as separate jobs; outputs are isolated under
`architecture_study/<model>/long_warm/seed_XX/`.

```bash
for seed in 0 1 2 3 4; do
  SEED="$seed" sbatch warm_start/run_tanh_mlp_long_warm_izar.sh
  SEED="$seed" sbatch warm_start/run_wide_mlp_long_warm_izar.sh
done
```

After the runs finish, create the mean and standard-deviation plots:

```bash
python warm_start/plot_architecture_study.py \
  --model three_layer_tanh_mlp --run-tag long_warm --seeds 0 1 2 3 4
python warm_start/plot_architecture_study.py \
  --model wide_relu_mlp --run-tag long_warm --seeds 0 1 2 3 4
```

The plotter reads the phase length from each `run_config.json`, aligns the cold
curve at epoch 700, and writes the plots into each model's `long_warm/multiseed/`
directory.

## Planned follow-up

Test LR rewarming from a random initialization, without the warm-start
initialization. The schedule timing and training budget are still to be
specified. This experiment has not been implemented or run; see
`EXPERIMENT_LOG.md` for the running record.

## Two-class CIFAR Gaussian clone with full empirical covariance

This experiment fits a two-component Gaussian mixture to the CIFAR-10
airplane (class 0) and automobile (class 1) images. It computes each class
mean and the full unbiased 3072 by 3072 covariance from all 5,000 corresponding
images in the official CIFAR-10 **training** split. The official test split is
not read by the fitting script. It is used only for a secondary final
evaluation after training. The covariance is not rank-truncated; generated
values are not clipped to the pixel range.

The generator parameters and the synthetic train and held-out samples are
created once, then reused unchanged for model seeds 0–4. The warm arm trains
for 350 epochs on a fixed balanced half of the synthetic training set, resets
Adam's state, then trains 350 epochs on the full synthetic set. The cold arm
starts from a fresh initialization and trains 700 epochs on the full set.
Both arms log synthetic held-out accuracy and cross-entropy each epoch. CIFAR's
official test subset for the two classes is evaluated only at the end.

Run these jobs from the repository root on Izar. Submit the one-time Gaussian
fit first, wait until it completes successfully, and only then submit one
training job per seed:

```bash
sbatch warm_start/prepare_cifar2_full_gaussian_izar.sh

# After the preparation job completes:
for seed in 0 1 2 3 4; do
  SEED="$seed" sbatch warm_start/run_cifar2_full_gaussian_izar.sh
done
```

Once all five training jobs finish, aggregate the per-seed plots and summaries:

```bash
python warm_start/plot_cifar2_full_gaussian.py --seeds 0 1 2 3 4
```

Generator artifacts are under
`warm_start/outputs/cifar2_full_gaussian/data/`. Per-seed curves, checkpoints,
and final secondary test metrics are under `seed_XX/`; aggregate artifacts are
under `multiseed/`. Preparation job `3272088` completed successfully and the
generator artifacts are present on Izar. No full-covariance model-training
jobs or per-seed outputs were found in the latest investigation; the
`ws-r18-cifar2` jobs in the queue are the separate natural-image class-pair
study. The plot shifts cold training right by 350 epochs to line
up its full-data phase with the warm arm's full-data phase. This is a visual
alignment; cold still receives 700 full-data epochs.

### Cat versus dog full-covariance Gaussian follow-up

The same generator and ResNet-18 runner now support CIFAR-10 cat (ID 3) and
dog (ID 5). The generator fits each full empirical covariance using only the
official training split and writes fixed synthetic train and held-out sets.
The trainer uses that saved class order to remap the real CIFAR-10 test labels
to model labels 0/1; test images are never used to fit the Gaussian. This run
uses its own `outputs/cifar2_cat_dog_full_gaussian/` directory so it cannot
overwrite the airplane/automobile artifacts.

Push the scripts and documentation from the local repository:

```bash
cd "/Users/matteabusato/Desktop/SPOC Lab/CatastrophicForgetting/catastrophic_forgetting"
git add warm_start/prepare_cifar2_full_gaussian.py \
  warm_start/run_cifar2_full_gaussian_experiment.py \
  warm_start/prepare_cifar2_full_gaussian_izar.sh \
  warm_start/run_cifar2_full_gaussian_izar.sh \
  warm_start/README.md warm_start/EXPERIMENT_LOG.md
git commit -m "Add cat dog full-covariance CIFAR experiment"
git push origin main
```

On Izar, pull and submit the one-time data preparation job:

```bash
cd /home/busato/catastrophic_forgetting
git pull --rebase origin main
sbatch warm_start/prepare_cifar2_full_gaussian_izar.sh
```

Check that preparation completed before submitting the five training seeds:

```bash
sacct -u busato -S today --format=JobID,JobName%24,State,Start,End,ExitCode \
  | grep ws-c2-catdog-fit

for seed in 0 1 2 3 4; do
  SEED="$seed" sbatch warm_start/run_cifar2_full_gaussian_izar.sh
done
```

After all five seeds complete, plot the cat/dog outputs explicitly:

```bash
source .venv/bin/activate
python warm_start/plot_cifar2_full_gaussian.py \
  --seeds 0 1 2 3 4 \
  --input-dir warm_start/outputs/cifar2_cat_dog_full_gaussian
```
