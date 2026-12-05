# Warm-start experiment log

This is the running record for experiments related to Figure 1 of Ash and
Adams, [*On Warm-Starting Neural Network Training*](https://arxiv.org/abs/1910.08475).
The paper compares training on half the CIFAR-10 data and then continuing on
all of it against training on all data from a fresh initialization. Its Figure
1 reports similar training performance but worse test performance for the
warm-started model.

## Current status

### Large-data warm-versus-fresh run — completed

The research update records a seed-0 run in our model setting:

- Dimensions: `d = P = P* = 100`; `T = 5`.
- Dataset size: `N = 800,000`; held-out test size: `10,000`.
- Warm-up: `400,000` updates, then `800,000` updates per final-training arm.
- Optimizer: SGD, batch size 1, learning rate `0.01`.
- Reported endpoint MSE: about `0.023` for warm initialization and `0.050`
  for fresh initialization.

The warm-initialized arm has lower training and test loss in this run. The
training errors differ, so this is not a matched-fit comparison. The plot and
slide are in `../research_update_beamer/Figures/rq3_warm_start_losses.png` and
`../research_update_beamer/main.tex`.

### CIFAR-10 Figure 1 reproduction — protocol implemented; completion unverified

`replicate_figure1.py` implements a five-seed reproduction with a held-out
third of CIFAR-10's training set. The warm arm trains for 350 epochs on half
the remaining fit data, then 350 epochs on all fit data. The cold arm trains
on all fit data for 700 epochs. It uses batch size 128, cross-entropy, no
augmentation or learning-rate schedule, and Adam at `0.001` (the paper's
Figure 1 caption does not state the optimizer; Adam follows the authors'
released implementation). Adam state is reset at the warm transition.

The code and run script are present, but `warm_start/outputs/` is absent from
the available workspace. Treat the reproduction as **not verified complete**
until its curves, summary, or checkpoints are available.

### Seed-0 re-warming continuations — protocols implemented; completion unverified

Two planned continuations start from the seed-0 half-data checkpoint and train
on the full fit split for 700 epochs with a cosine learning-rate schedule from
`1e-2` to `1e-3`:

1. `lr_rewarm`: changes the learning-rate schedule only.
2. `lr_rewarm_project`: uses the same schedule and projects convolutional and
   linear weight tensors to their seed-0 initialization norms after each
   optimizer update. BatchNorm parameters and buffers are not projected.

The README describes these runs as adapting ELR re-warming; they are not the
paper's exact cyclic schedule. Their local output directories and checkpoint
prerequisite are absent, so completion and results are not yet verified here.

## Next experiment

The research update specifies a repeated-pass experiment with `N = 10,000`
(5,000 in the first-stage subset), 400,000 warm-up updates, and 800,000 final
updates per arm. It is marked as pending in the slide deck. Record results
here when runs and metrics are available.

## Planned next phase: long-run convergence and loss tracking

Requested on 2026-11-25. The goal is to test whether warm initialization,
cold initialization, and warm initialization with the LR re-warming schedule
approach the same generalization performance after substantially longer
training, across seeds, while tracking their loss trajectories.

### Proposed comparison protocol

- Run seeds `0–4`, keeping each seed's train/held-out split paired across all
  three arms.
- Continue each arm to a common target of 3,500 full-data epochs, and extend
  further if held-out metrics are still changing at that point. The warm
  baseline endpoint has 350 full-data epochs (plus 350 half-data epochs); the
  cold endpoint has 700 full-data epochs; the LR-rewarmed endpoint has 700
  full-data epochs after the same 350-epoch half-data warm-up. Thus the
  continuation adds 3,150 epochs to warm and 2,800 to cold and LR-rewarmed.
- For the LR-decay arm, retain its existing cosine schedule during its first
  700 full-data epochs, ending at `1e-3`; continue the added phase at `1e-3`.
  Continue the standard warm and cold arms at their existing `1e-3` rate.
- Reset Adam state at the start of the continuation, as the existing saved
  model checkpoints do not include optimizer state. If resumable continuation
  checkpoints are produced, save optimizer state in those checkpoints.
- Log each epoch's mean training cross-entropy, held-out cross-entropy,
  training accuracy, held-out accuracy, and learning rate. Save periodic model
  checkpoints so a long run can resume without losing its trajectory.
- Compare per-seed held-out accuracy and loss at common training horizons,
  plus the mean and standard deviation across seeds. Accuracy convergence
  should be judged alongside held-out loss, since similar accuracy can conceal
  different confidence/calibration behavior. Loss curves describe optimization
  trajectories; by themselves they do not map the full loss landscape.

### Status and prerequisites

The long-run protocol is now being executed. A resumable runner is available
as `continue_long_run.py`; it writes per-epoch loss/accuracy curves and
periodic checkpoints with optimizer state. The re-warming script now accepts
`--seed`, so the LR-decay endpoint can be generated for seeds 0–4 from their
`warm_after_half.pt` checkpoints. Example for seed 1:

```bash
python warm_start/continue_seed0_rewarming.py \
  --seed 1 --variant lr_rewarm \
  --output-dir warm_start/outputs/seed_01/lr_rewarm
```

On Izar, `run_lr_rewarm_array_izar.sh` submits the LR-decay run for seeds 0–4
as an array. Once the endpoints exist, `run_long_run_izar.sh` submits the
resumable long-run comparison.

Once the warm and cold Figure 1 endpoints and the LR-rewarmed endpoint exist
for each seed, continue them to the proposed horizon with:

```bash
python warm_start/continue_long_run.py \
  --seeds 0 1 2 3 4 --target-full-data-epochs 3500
```

The outputs/checkpoints are on Izar and are not present in this local
workspace. The user confirmed the warm, cold, and LR-rewarm endpoint files for
seeds 0–4 on Izar; the LR-rewarm array job was `3265795`. The long-run job
`3265892` was submitted on 2026-11-25 and observed running on node `i51` at
21:40 Zurich time. It targets 3,500 full-data epochs for all five seeds. No
long-run metrics have been reported yet. Its Slurm logs are
`warm-start-long-3265892.out` and `warm-start-long-3265892.err` in the Izar
repository root. Add completion state, output paths, and metrics when they are
available.

### Remaining actions for this phase

1. Monitor job `3265892`; if it reaches the time limit, resubmit
   `sbatch warm_start/run_long_run_izar.sh` to resume from the latest checkpoint.
2. Confirm all 15 seed/method runs reach full-data epoch 3,500. Inspect
   `outputs/long_run/trajectory_summary.csv`, `summary_by_seed.csv`, and
   `summary_across_seeds.csv` after completion.
3. Plot held-out accuracy and train/held-out cross-entropy against full-data
   epochs, with per-seed traces and mean ± standard deviation. Compare paired
   per-seed endpoint differences for warm vs cold and LR-rewarmed vs cold.
4. Before calling the arms converged, check that the held-out accuracy gap is
   small across seeds and that held-out accuracy/loss have plateaued near the
   final horizon. If they have not plateaued, extend the same runs to a longer
   common horizon using the saved checkpoints.
5. Add the plots, endpoint values, across-seed spread, and conclusion here.

## Proposed architecture experiment: reduced-depth ResNet

The first architecture experiment will test only the original warm-start and
cold-start arms, one seed at a time. The LR-decay arm and other architectures
are out of scope for this first pass.

### Model and question

Use the same CIFAR ResNet stem, BasicBlock definition, stage widths
`16/32/64/128`, downsampling shortcuts, BatchNorm, and classifier as the
current CIFAR ResNet-18 reproduction. Reduce depth from two BasicBlocks per
stage (`[2,2,2,2]`) to one per stage (`[1,1,1,1]`). This keeps the residual and
convolutional structure while reducing depth and capacity. Record the exact
parameter count from the instantiated model in the run metadata.

Question: does the warm-versus-cold generalization gap remain with a smaller,
shallower residual network?

### Matched protocol

- Start with seed `0`, using the same seed-0 split as the ResNet-18 runs: a
  random one-third held out, with half of the remaining fit set used for
  warm-start training.
- Warm arm: 350 epochs on half the fit set, then 350 epochs on the full fit
  set, resetting Adam state at the transition.
- Cold arm: fresh initialization and **350 epochs** on the full fit set.
- Keep the current settings: batch size 128, Adam at `1e-3`, cross-entropy,
  weight decay 0, channel normalization mean/std `0.5`, no augmentation, and
  no learning-rate schedule.
- Use paired train/held-out examples and matching data-loader seeds across
  warm and cold arms. Use the same initialization seed offsets as the current
  protocol where tensor shapes allow.
- Log per-epoch training and held-out cross-entropy and accuracy, epoch and
  wall-clock time. Save the warm transition checkpoint and both final
  checkpoints. Outputs go under `warm_start/outputs/small_resnet/seed_XX/`.

This intentionally uses 350 cold full-data epochs, as requested. The warm arm
also has its 350-epoch half-data phase, so the arms do not have equal total
training examples or optimizer updates; report those counts and wall-clock
times alongside generalization results.

### Protocol comparison with the original ResNet-18 run

The reduced-ResNet run keeps the core data and optimizer settings, but it is
not an architecture-only comparison against the original multiseed run:

- The original cold arm ran 700 full-data epochs; the reduced-ResNet cold arm
  ran 350.
- The original reproduction used seeds 0–4; the reduced-ResNet result is seed
  0 only.
- The original cold arm used sampler seed `seed + 403`; the reduced-ResNet cold
  arm uses `seed + 402` to match the warm arm's full-data batch order.

The seed-0 split, warm schedule, batch size, optimizer, learning rate, weight
decay, loss, normalization, augmentation policy, initialization seed offsets,
and warm-transition optimizer reset match. To attribute differences more
cleanly to architecture while keeping the requested 350-epoch cold protocol,
rerun the original ResNet-18 at seed 0 with 350 cold epochs and the same cold
sampler seed before making a direct cross-architecture comparison.

### Decision after seed 0

Compare endpoint held-out accuracy and loss, the full learning curves, and
training accuracy/loss to check whether both arms optimized adequately. If the
warm-versus-cold behavior appears and the model fits the training set, repeat
with the remaining seeds one at a time before making an across-seed claim. If
both arms underfit or fail to optimize, label any architecture-specific tuning
as a separate follow-up rather than changing this matched first pass.

The self-contained runner `run_small_resnet_experiment.py` and Izar job script
`run_small_resnet_izar.sh` are implemented. Seed-0 job `3265916` completed
successfully on 2026-11-26 after 2:44:52. Its logs are
`warm-start-small-resnet-3265916.out` and
`warm-start-small-resnet-3265916.err` in the Izar repository root. Results are
under `warm_start/outputs/small_resnet/seed_00/`:

- Parameter count: `308,826`.
- Warm held-out accuracy/loss: `73.69%` / `2.220`.
- Cold held-out accuracy/loss: `75.23%` / `1.899`.
- Warm minus cold: `-1.54` percentage points accuracy and `+0.321` held-out
  cross-entropy.
- Both arms reached 100% training accuracy with near-zero final training
  cross-entropy. The cold held-out accuracy was still fluctuating slightly in
  the final epochs.

The recorded held-out metric uses the reserved third of CIFAR-10's training
set; this run did not evaluate on the official CIFAR-10 test split. The plotter
`plot_small_resnet.py` produces `accuracy_curves.png` from `curves.csv`.
Submit other seeds one at a time with `SEED=1 sbatch
warm_start/run_small_resnet_izar.sh`, changing the seed as needed. The
architecture candidates were revised after inspecting this result; see the
architecture-study section below. The raw-pixel linear-softmax candidate was
replaced with a wider nonlinear MLP at the user's request that each model be
capable of fitting the training set.

## Update convention

For each new run, add its date or run identifier, question, protocol changes,
completion state, key metrics, and paths to the raw outputs or plots. Keep
planned or code-only experiments distinct from runs with inspectable results.

## Architecture study: four warm-versus-cold comparisons — code prepared

Requested after the reduced-ResNet seed-0 result. The user asked to try four
different architectures, retain the CIFAR-10 data and established metrics,
and use models with enough capacity to fit the fit split. They selected a
wider nonlinear replacement when informed that raw-pixel linear softmax is
not a suitable full-fit candidate.

Four independent Python entrypoints and four Izar SBATCH scripts are now in
`warm_start/`:

| Model | Python entrypoint | Izar script | Configuration |
| --- | --- | --- | --- |
| Three-layer tanh MLP | `run_tanh_mlp_experiment.py` | `run_tanh_mlp_izar.sh` | 2048, 2048 hidden units |
| Wide ReLU MLP | `run_wide_mlp_experiment.py` | `run_wide_mlp_izar.sh` | 4096, 4096 hidden units |
| Plain CNN | `run_plain_cnn_experiment.py` | `run_plain_cnn_izar.sh` | Four conv blocks, channels 32/64/128/256, no skip connections |
| Tiny Vision Transformer | `run_tiny_vit_experiment.py` | `run_tiny_vit_izar.sh` | Patch size 4, width 256, depth 4, 8 attention heads |

The shared implementation is `architecture_experiment_common.py`. It uses the
same CIFAR-10 training-set partition and preprocessing as the reduced-ResNet
run: a paired seeded two-thirds fit split and one-third held-out split,
normalization to mean/std 0.5, no augmentation, batch size 128, Adam at
`1e-3`, zero weight decay, and cross-entropy. Warm start runs 350 half-fit
epochs then 350 full-fit epochs, resetting Adam state at the transition. Cold
start runs 350 full-fit epochs. This is the reduced-ResNet schedule requested
for the architecture comparison, not the original ResNet-18's 700-epoch cold
arm.

Each run saves the same principal metrics at every epoch: train and held-out
cross-entropy and accuracy, learning rate, stage and total epoch, example and
update counts, plus elapsed time. It also saves configuration, warm-half,
warm-final, and cold-final checkpoints, and final train/held-out loss and
accuracy in `summary.json`. Output root is
`warm_start/outputs/architecture_study/<model>/seed_XX/`. The summary reports
`fit_reached_100_percent` for each endpoint. The selected widths/depths are
intended to provide ample capacity, but actual full fitting after this fixed
schedule must be verified from that flag; no results exist until the jobs are
run.

The four SBATCH scripts default to seed 0 and request one GPU, 4 CPUs, 16 GB,
and 24 hours. Submit each from the repository root. Other seeds can be
submitted individually using `SEED=1 sbatch ...`. The four jobs were submitted
as Slurm jobs `3266397`–`3266400`. The user reports that they have finished;
exit states and result files have not yet been inspected in this workspace.
Use `plot_architecture_study.py` to plot per-epoch train and held-out accuracy
and cross-entropy from a selected model's `curves.csv`. The cold curve is
phase-aligned at epoch 350 for plotting only. The held-out set is the reserved
third of the CIFAR-10 training set, not the official test set.

## Long-run convergence job status

The long-run job `3265892` (`ws-long-run`) was still running alongside the
architecture jobs in the last supplied queue snapshot. The user subsequently
reports that all jobs have finished. This run continues the warm, cold, and
LR-rewarmed arms for seeds 0–4 toward a shared 3,500 full-data epochs, logging
per-epoch train/held-out losses and accuracies and learning rates. Its outputs
and final Slurm state have not yet been inspected here; see
`outputs/long_run/` and the long-run section above for expected files.
`plot_long_run.py` joins the continuation curves with the earlier per-seed
Figure 1 and LR-rewarm logs in `outputs/seed_XX/`, then plots the complete
histories. It uses total training epoch, repeats x-axis labels in all panels,
and marks epoch 350. If earlier curve files are absent, it falls back to
continuation histories or endpoint summaries. Output:
`outputs/long_run/long_run_metrics.png`.

## To do: LR rewarming from scratch

Run a cold-start experiment from random initialization that uses the
LR-rewarming schedule. This will test the schedule without the warm-start
initialization. The schedule timing and training budget still need to be
specified; no code or results are recorded yet.

## Extended MLP warm-phase comparison — code prepared

Follow-up to the five-seed architecture plots, where cold start ended with
higher held-out accuracy than warm start across all four models. The tanh and
wide ReLU MLPs did not reach 100% fit accuracy under the original schedule, so
this rerun gives them a longer opportunity to fit while preserving a matched
cold control:

- Warm: 700 epochs on the same half of the fit split, then 700 epochs on the
  full fit split, with a fresh Adam optimizer at the transition.
- Cold: 700 epochs on the full fit split.
- Models: `three_layer_tanh_mlp` and `wide_relu_mlp`.
- Seeds: 0–4, paired per seed across warm and cold within each run.
- Other protocol: unchanged CIFAR-10 partitioning, normalization, no
  augmentation, batch size 128, Adam at `1e-3`, zero weight decay, and
  per-epoch train/held-out cross-entropy and accuracy logging.
- Output roots: `outputs/architecture_study/<model>/long_warm/seed_XX/`.

The configurable epoch counts are implemented in
`architecture_experiment_common.py`; submit with
`run_tanh_mlp_long_warm_izar.sh` and `run_wide_mlp_long_warm_izar.sh`. The
architecture plotter accepts `--run-tag long_warm`, reads the warm phase
length from each run config, and aligns the cold curves at epoch 700. This
experiment is prepared but has not yet been submitted or run.

## CIFAR class-Gaussian clone — code prepared

Planned after the user asked to replace natural CIFAR images with controlled
synthetic data while retaining the original Figure 1 ResNet-18 and schedule.
This follows the class-conditional Gaussian-clone idea of [Refinetti, Ingrosso,
and Goldt (2023)](https://proceedings.mlr.press/v202/refinetti23a.html): a
separate Gaussian per class preserves first/second-order statistics while
removing much of the higher-order image structure.

- Per seed, split the CIFAR-10 training set using the Figure 1 split. Fit
  Gaussian parameters from that seed's fit split only; do not use the real
  held-out split to fit the generator.
- Match each class mean and approximate its pixel covariance using randomized
  rank-128 PCA plus a per-pixel diagonal residual. Do not clip generated
  pixels, since clipping would alter the fitted moments.
- Generate a fresh 33,333-example synthetic fit set and an independent
  16,667-example synthetic held-out set from the fitted class-conditional
  mixture. Evaluate the untouched 16,667-example real held-out split as a
  secondary transfer measure.
- Use the CIFAR ResNet-18 from `replicate_figure1.py`. Warm: 350 epochs on
  half the synthetic fit set, then 350 on all of it with fresh Adam state.
  Cold: 700 epochs on all synthetic fit data.
- Keep batch size 128, Adam `1e-3`, zero weight decay, cross-entropy, no
  augmentation, and normalization to mean/std `0.5`.
- Log train metrics plus synthetic-held-out and real-held-out loss/accuracy
  every epoch. Save generator statistics, run config, warm-half/final and
  cold-final checkpoints, and endpoint differences in
  `outputs/synthetic_gaussian/seed_XX/`.

Implementation: `run_gaussian_clone_experiment.py`,
`run_gaussian_clone_izar.sh`, and `plot_gaussian_clone_experiment.py`. The
runner supports seeds 0–4. Jobs `3271103`–`3271107` were submitted for seeds
0–4. In the latest Slurm update supplied by the user, jobs `3271103` and
`3271104` completed with exit code 0; jobs `3271105`, `3271106`, and `3271107`
were still running, around epoch 400 of the full-data cold-start phase. Their
current state and final results are unverified from this workspace. The
low-rank covariance approximation is approximate: it retains
the leading 128 covariance directions and diagonal residual, not every pixel
cross-correlation.

`plot_gaussian_generator_stats.py` reconstructs each seed's ten 3072x3072
approximate covariance matrices and plots them with a shared color scale; it
also plots the ten mean images. Outputs go under the seed's `diagnostics/`
directory. This diagnostic script has been prepared but not run in this local
workspace because the cluster run outputs are not mounted here.

## Cross-domain and simplified-model follow-ups — planned

Added 2026-11-30 following supervisor feedback. The CIFAR Gaussian-clone run
above is a separate 10-class image experiment with ResNet-18. The proposed
binary synthetic study below is intended to be a simpler, more interpretable
teacher/student experiment; it should not be conflated with the CIFAR clone.

### 1. Original ResNet-18 on a two-class CIFAR-10 subset

- Keep two CIFAR-10 classes, selected and recorded before running; make the
  fit/held-out and warm-half splits fixed and stratified by class for each seed.
- Retain the original ResNet-18 body and the Figure 1 warm/cold schedule:
  warm trains 350 epochs on half the fit split and 350 on all of it; cold
  trains 700 epochs on all fit data. Change the classifier head to two logits.
- Keep the established optimizer, batch size, loss, preprocessing and
  evaluation metrics. Run seeds 0–4 with paired splits and initializations.
- Report train and held-out accuracy/cross-entropy; use the official CIFAR-10
  test set only as a secondary final evaluation if desired.

Implementation is prepared in `run_resnet18_crossdomain.py`, with
`run_resnet18_cifar2_izar.sh`. The default CIFAR pair is airplane versus
automobile (class IDs 0 and 1); the runner records this in `run_config.json`.
It preserves the original three-channel ResNet-18 body and changes only the
classifier to two logits. Outputs are isolated under
`outputs/resnet18_cifar2/seed_XX/`. The job has not been submitted.

This tests whether the CIFAR result needs ten classes while keeping the image
domain and architecture nearly fixed. It is the first planned follow-up.

### 2. Original ResNet-18 protocol on MNIST

- Use MNIST's training data for a fixed, seeded fit/held-out split; stratify
  by class. Preserve the official MNIST test split for a secondary final
  check.
- Keep the ResNet-18 architecture and the same 350-half + 350-full warm
  schedule versus 700-full cold schedule. Adapt only the input handling and
  classifier output for MNIST, and record the exact preprocessing/model
  changes in the run config.
- Pair warm/cold runs by seed and log per-epoch train and held-out
  cross-entropy and accuracy.

Implementation is prepared in `run_resnet18_crossdomain.py`, with
`run_resnet18_mnist_izar.sh`. MNIST images are converted to three channels and
padded by two pixels per side, preserving the original ResNet-18 input stem
and 32x32 spatial size. The ten-class output is retained. The runner logs the
reserved stratified training-set holdout each epoch and evaluates the official
test split only at the final checkpoints. Outputs are isolated under
`outputs/resnet18_mnist/seed_XX/`. The job has not been submitted.

This is a second-image-dataset replication, not a clean test of dataset alone
if input preprocessing or the model stem changes.

### 3. WikiText-2 with a small decoder-only transformer — later

Use next-token language modeling, with the official train/validation/test
partitions. Warm training uses a fixed half of the training corpus before
switching to all training text; cold training uses all training text from
initialization. Match optimizer updates or processed tokens, not nominal
epochs. Record validation cross-entropy and perplexity throughout, and reserve
test evaluation for the final comparison. This changes both modality and task,
so interpret it as a generality check rather than an isolated dataset effect.

### 4. Binary synthetic teacher/student study — later

Begin with balanced two-class data generated from a controlled distribution,
such as `x | y=±1 ~ N(±mu, Sigma)`, and a linear perceptron/logistic student.
Choose parameters that make the training problem fit-able, then vary signal
separation/noise to include a harder setting. Compare warm, cold and LR-rewarm
training with fixed train sets and fresh independent synthetic test samples.
Track training fit, test classification error and cross-entropy. Once the
simple baseline is understood, vary the student architecture and then test
whether the result depends on model capacity or a mixture-of-experts design.

This is the theory-oriented synthetic experiment. It is distinct from fitting
ten Gaussians to CIFAR pixels and training ResNet-18.

### 5. Two-class CIFAR Gaussian clone with full empirical covariance

Prepared 2026-12-01 as a controlled follow-up to the low-rank 10-class
Gaussian clone. Fit the two class means and **full unbiased empirical
covariance matrices** once, using only all 5,000 airplane and all 5,000
automobile images from CIFAR-10's official training split. The official test
images are excluded from both moment estimation and synthetic data generation.
The full 3072-dimensional covariances are saved, and samples are generated by
full eigendecomposition without rank truncation. Numerical negative
eigenvalues are clipped only when their magnitude is within the documented
roundoff tolerance; there is no pixel-range clipping.

Save a fixed 10,000-example balanced synthetic training set and a separate
10,000-example balanced synthetic held-out set. Reuse those exact sets for
every model seed, and use one fixed balanced half-training subset for the warm
first phase. This ensures the generator does not change with model seed.
Train the original CIFAR ResNet-18 with a 2-logit head using the existing
protocol: warm 350 epochs on half then 350 on all synthetic training examples
(reset Adam at the transition), versus cold 700 epochs on all examples.
Evaluate the synthetic held-out set each epoch. Evaluate the official CIFAR
test examples from classes 0 and 1 only at the final checkpoints as a
secondary, distribution-shift check.

Implementation is prepared in `prepare_cifar2_full_gaussian.py`,
`run_cifar2_full_gaussian_experiment.py`, and
`plot_cifar2_full_gaussian.py`; Izar entrypoints are
`prepare_cifar2_full_gaussian_izar.sh` and
`run_cifar2_full_gaussian_izar.sh`. First submit and complete the generator
preparation job. Then submit one seed job each for seeds 0–4. Plot and summary
aggregation is run after all jobs finish. No jobs have been submitted from
this workspace.

### Live queue visibility

This local workspace has no Slurm `squeue`/`sacct` commands, so it cannot
confirm live job states. Use `squeue -u busato` on Izar for the current queue
and `sacct` for completed job states. The latest reported state is recorded
above; it is not a live status query.

## Results and job status reconciliation — 2026-12-03

This section records later results and supersedes earlier entries above that
still describe these experiments as planned, unsubmitted, or uninspected. Job
states below are user-reported; this workspace cannot query Izar live.

### Completed and visually reviewed

- **Long-run CIFAR-10 warm/cold/LR-rewarm:** a plot through 3,500 full-data
  epochs was generated and discussed. The displayed held-out accuracies ended
  close together, while held-out cross-entropies separated substantially,
  particularly for LR re-warming. This was a visual review; the final
  per-seed summaries and exact number of completed seeds still need checking
  in `outputs/long_run/` before quoting aggregate numbers.
- **Four CIFAR-10 architecture comparisons:** five-seed plots were generated
  for the tanh MLP, wide ReLU MLP, plain CNN without skips, and tiny ViT.
  Qualitatively, cold-start ended with higher held-out accuracy in each plot.
  A paired per-seed endpoint table and uncertainty analysis have not yet been
  reviewed. The proposed 700-epoch warm-phase follow-up for the two MLPs is
  implemented, but no submission was reported.
- **Ten-class low-rank CIFAR Gaussian clone:** the five-seed aggregate plot was
  generated and reviewed. On the real CIFAR held-out split, cold-start had
  lower cross-entropy while accuracy was similar. The synthetic held-out
  accuracy was near saturation. Mean-image and approximate rank-128 covariance
  diagnostics were also generated and inspected. A numerical paired summary
  remains to be extracted from the CSVs.
- **ResNet-18 on CIFAR-2, airplane versus automobile (0/1):** corrected jobs
  `3273320`–`3273324` completed with exit code 0. Their five-seed held-out plot
  was generated with the x-axis capped at 700. Accuracy and cross-entropy
  curves were visually close by the end, with no clear warm/cold gap for this
  pair. The official test endpoint summaries have not yet been tabulated.
- **Full-covariance CIFAR-2 Gaussian preparation:** preparation job `3272088`
  (`ws-cifar2-gauss-fit`) completed on 2026-12-01 with exit code 0. Izar has
  `generator_config.json`, `generator_stats.npz`, and `synthetic_data.npz` in
  `outputs/cifar2_full_gaussian/data/`. The reported `sacct` query found no
  `ws-cifar2-fullg` model-training jobs, and `find` found no seed curves,
  summaries, configs, or final checkpoints. The generator is ready; the
  ResNet training jobs have not yet been submitted.

### Completed runs that still need valid quantitative analysis

- **Earlier ResNet-18 MNIST batch:** jobs `3271999`, `3272001`, `3272003`,
  `3272005`, and `3272007` completed with exit code 0. Their per-epoch
  evaluation loader used the full MNIST training set, so those evaluation
  curves are not held-out results. The training curves are usable, and the
  final official MNIST test metrics were saved in the per-seed summaries; those
  official-test values are now plotted by
  `plot_legacy_mnist_official_test.py`, which deliberately uses only the
  final official-test metrics and excludes the invalid per-epoch evaluation
  curves. Run it with `--input-dir warm_start/outputs/resnet18_mnist
  --seeds 0 1 2 3 4` on Izar.
- **Architecture study:** the visual conclusion above has not been backed by
  paired per-seed difference estimates or confidence intervals.
- **Long-run and Gaussian-clone studies:** plots were discussed, but exact
  seed counts, missing runs, and paired endpoint statistics still need to be
  checked against `summary_by_seed.csv` and `summary_across_seeds.csv` on Izar.

### Failed, corrected, or awaiting runs

- **Initial CIFAR-2 jobs:** jobs `3271998`, `3272000`, `3272002`, `3272004`,
  and `3272006` failed because original CIFAR class IDs were not remapped to
  the two output labels. The runner and loader were corrected afterward.
- **Corrected MNIST batch:** jobs `3273325`–`3273329` were still running on
  nodes `i12`, `i46`, `i08`, `i33`, and `i45` in the latest queue snapshot.
  They use the corrected reserved held-out loader. No completion state or
  plots have been reported since that snapshot.
- **Additional CIFAR class pairs:** five seeds were submitted for cat/dog
  (3/5), automobile/truck (1/9), and airplane/frog (0/6). Outputs are
  separated under `outputs/resnet18_cifar2_<pair>/seed_XX/`. Jobs
  `3273976`–`3273990` were all pending for Priority in the latest queue
  snapshot. These are the natural-image pair experiments, not the
  full-covariance Gaussian training jobs.
- **WikiText-2 pilot:** job `3273330` failed because the old dataset S3 source
  returned a certificate hostname mismatch; the corrected path-style S3 URL
  then returned 403. The runner now downloads a pinned Salesforce Hugging
  Face Parquet revision and converts it to token files. Izar's `curl` check
  followed the Hugging Face redirect and got HTTP 200. The runner requires
  `pyarrow`. Corrected pilot job `3273973` (`ws-wikitext2`) was pending for
  Priority in the latest queue snapshot.
- **Full-covariance Gaussian model training** and the **binary synthetic
  teacher/student experiment** remain without confirmed training results.

### Best next analysis pass

1. On Izar, inspect `outputs/long_run/summary_by_seed.csv` and
   `summary_across_seeds.csv`; verify all seed/method endpoints before
   reporting the 3,500-epoch conclusion.
2. Aggregate the five earlier MNIST jobs' `official_test_accuracy` and
   `official_test_loss` by seed and method. Do not use their per-epoch
   full-training-set evaluation curves as generalization metrics.
3. Extract paired warm-minus-cold final held-out accuracy and cross-entropy
   differences for the four architecture runs and low-rank Gaussian runs.
4. Once the corrected MNIST and new CIFAR-2 pair jobs finish, plot and compare
   their reserved held-out curves and official-test endpoints.

### Simple models on CIFAR-2 — airplane/automobile completed; cat/dog configured

Two standalone runners are prepared for the airplane/automobile pair (class
IDs 0/1): a linear two-logit perceptron over flattened CIFAR pixels, and a
three-layer MLP with 512- and 256-unit ReLU hidden layers. Each run uses a
seeded, class-stratified split of the official CIFAR-10 training images: two
thirds for fitting and one third reserved for held-out evaluation. Both
architectures use the same split and preprocessing for a given seed. The
official CIFAR test subset is evaluated only at the end.

For each architecture and seed, the warm arm trains 350 epochs on a fixed
balanced half of the fit split, resets Adam state, and trains another 350
epochs on the whole fit split. The cold arm starts from scratch and trains
350 epochs on the whole fit split. Both use Adam (1e-3), batch size 128,
cross-entropy, no weight decay, and no augmentation. This is the requested
schedule, but it gives warm twice as many epochs and examples processed as
cold; comparisons should report that budget difference alongside held-out
metrics. The airplane/automobile five-seed runs completed successfully in
jobs `3274007`–`3274016`; outputs are under each architecture's
`airplane_automobile/seed_XX/` directory.

The current plots suggest that cat/dog has a noticeably larger train-to-held-
out accuracy gap than automobile/truck or airplane/frog. A CPU-only local
analysis script is now prepared for cat/dog, automobile/truck, airplane/frog,
and the earlier airplane/automobile pair. It uses the same seeded,
stratified 2/3 fit and 1/3 held-out split as the ResNet runs; it computes
per-pixel means and variances from fit images only, compares fit-to-held-out
representativeness, and excludes CIFAR-10's official test split. It writes CSV
summaries and figures with live timestamped progress logs. This is exploratory
and should not be treated as a causal explanation by itself.

The follow-up feature-space analysis is implemented in
`analyze_cifar_pair_features.py` with Izar entrypoint
`analyze_cifar_pair_features_izar.sh`. It reads final warm/cold ResNet
checkpoints for all four pairs and seeds, extracts a seeded sample of
penultimate features from fit and held-out images, fits each PCA projection
only on fit features, and reports centroid/spread and held-out nearest-fit-
centroid metrics. It does not use the official CIFAR-10 test split. Submit
after all original CIFAR pair checkpoints are present on Izar.

The cat/dog perceptron and MLP runs use class IDs 3 and 5, five seeds per
model, and the same warm/cold protocol. The ten jobs (`3274529`–`3274538`)
have now finished, as reported by the user. Their outputs are under each
model's `cat_dog/seed_XX/` directory. The plotter
`plot_cifar2_simple_models.py` aggregates all five seeds and produces the
training/held-out accuracy and cross-entropy plots, plus summary CSVs. The
plot command is `python warm_start/plot_cifar2_simple_models.py --pair
cat_dog --seeds 0 1 2 3 4`; the figure and summaries go under
`warm_start/outputs/cifar2_simple_models/cat_dog/multiseed/`.

The user wants to test the same simple architectures on class pairs that have
not been used in the previous experiments, to find whether any pair produces
a pronounced generalization gap. Previously tested pairs are airplane/
automobile (IDs 0/1), cat/dog (3/5), automobile/truck (1/9), and airplane/
frog (0/6); exclude these from the new-pair search. This leaves 41 of the 45
unordered CIFAR-10 pairs. The first screen is implemented in
`run_cifar2_unseen_pair_screen_izar.sh`: one seed per model/pair, with both
architectures run sequentially inside each allocation. It distributes all 41
pairs across 20 Slurm array tasks (task 0 has three pairs; the other tasks
have two), with at most five concurrent tasks. This is 82 model runs in 20
Slurm jobs. `plot_cifar2_simple_pair_screen.py` writes a cross-pair figure and
summary CSV after the screen; promising pairs should then be confirmed with
five seeds. Treat the screen as exploratory and report seed variability.

### Newly reported experiment completions — plotting pending

On 2026-12-03, the user reported that the full-covariance CIFAR-2 Gaussian
training, WikiText-2 decoder run, and corrected five-seed ResNet-18 MNIST
batch (`3273325`–`3273329`) have finished. The local workspace does not contain
their run outputs, and Izar was not reachable from this environment, so seed
completeness and metrics have not yet been verified here. The user shared the
full-covariance plot: airplane/automobile accuracy saturates near 1.0 on both
training and synthetic held-out data, with no visible accuracy generalization
gap. The user reports a similar saturation/no-gap result for corrected MNIST.
The full-covariance and MNIST plotters already exist. A standalone WikiText-2
plotter is available as `plot_wikitext2.py`.

The WikiText curves are at
`outputs/wikitext2_pilot_hf/seed_00/seed_00/curves.csv`. The extra nested
`seed_00` occurs because the Slurm `OUTPUT_DIR` already ended in `seed_00`
and the runner appends its own seed directory. To plot this run, pass
`outputs/wikitext2_pilot_hf/seed_00` as `--input-dir`, and use a separate
`--output-dir` for the generated figure.

The pilot plot is too sparsely sampled because it used `EVAL_EVERY=250` with
only 600 total updates: regular evaluations occurred at updates 250, 500, and
600, plus the warm phase boundary at update 200. The warm split was
`200 half-data + 400 full-data` because the runner defaulted to one third of
the budget for half-data. The cold arm received 600 full-data updates; its
plot is shifted by 200 updates to align its full-data phase, which makes its
visible x range extend to 800. This alignment is only for visualization.

For the next WikiText run, use 800 total updates, with 400 warm half-data
updates followed by 400 warm full-data updates; cold gets 800 full-data
updates. Evaluate every 50 updates to make the curves readable. The runner
now accepts `--half-data-updates`, and the Izar wrapper accepts
`HALF_DATA_UPDATES`. Set `OUTPUT_DIR` to a run root, not to a `seed_XX`
directory; the runner appends the seed directory itself. This avoids another
unintended nested `seed_00`.

### CIFAR-2 full-covariance Gaussian run: cat versus dog

The airplane/automobile full-covariance run saturates accuracy and does not
show a visible generalization gap. Next, run the same experiment with cat and
dog (CIFAR-10 class IDs 3 and 5) to test whether the pair associated with a
larger gap in the natural-image ResNet runs behaves differently under a
Gaussian approximation. Estimate each class's mean and full covariance using
only its CIFAR-10 training images, generate fixed synthetic train and held-out
sets, then run the existing ResNet-18 warm/cold schedule and evaluate the real
two-class test split secondarily. The preparation script now accepts class IDs;
the cat/dog Slurm entrypoints use IDs 3 and 5 and write to the separate
`outputs/cifar2_cat_dog_full_gaussian/` root. The trainer reads class IDs and
names from generator metadata and maps official test labels to binary model
labels 0/1. Keep the same five-seed protocol for comparison. Fit the Gaussian
once, wait for successful completion, then submit seeds 0–4.

### Izar queue snapshot and handoff — 2026-12-04

The user supplied this `squeue` snapshot. All listed work was pending for
Priority at the time; these are historical states and must be refreshed before
acting:

- `3275026_[…]`, `ws-c2-newpairs`: the 20-task array in
  `run_cifar2_unseen_pair_screen_izar.sh` (array indices 0–19, concurrency
  capped at five). It screens the 41 CIFAR-10 pairs not previously tested,
  using seed 0 and running both perceptron and three-layer MLP sequentially
  for each assigned pair. Outputs are written to
  `outputs/cifar2_perceptron/<pair>/seed_00/` and
  `outputs/cifar2_three_layer_mlp/<pair>/seed_00/`.
- `3275049`–`3275053`, `ws-c2-catdog`: five full-covariance CIFAR-2 Gaussian
  training seeds, class IDs 3 and 5 (cat/dog). These require the separate
  preparation artifacts at
  `outputs/cifar2_cat_dog_full_gaussian/data/`; per-seed outputs go under
  `outputs/cifar2_cat_dog_full_gaussian/seed_XX/`.
- `3275054`–`3275058`, `ws-wikitext2`: five WikiText-2 seeds. Requested
  settings are 800 warm half-data updates followed by 800 warm full-data
  updates; the cold arm receives 1,600 full-data updates. Evaluation is every
  50 updates. The output root is
  `outputs/wikitext2_800_800/`, with one `seed_XX/` directory per seed.

For the next chat, first refresh status and inspect artifacts; do not assume
the queue snapshot still applies:

```bash
cd /home/busato/catastrophic_forgetting
squeue -u busato --format="%.18i %.24j %.8T %.20R"
sacct -u busato -S 2026-12-04 \
  --format=JobID,JobName%24,State,Start,End,Elapsed,ExitCode \
  | grep -E 'ws-c2-newpairs|ws-c2-catdog|ws-wikitext2'
find warm_start/outputs/cifar2_cat_dog_full_gaussian \
  warm_start/outputs/wikitext2_800_800 \
  -type f \( -name run_config.json -o -name curves.csv \
    -o -name summary.json -o -name summary_by_seed.csv \) -print
```

The CIFAR pair-screen job is an array, so inspect its task records with
`sacct -j 3275026`; do not pass `3275026-3275048` as a job range. Once all
screen tasks finish, aggregate the seed-0 exploratory screen with:

```bash
python warm_start/plot_cifar2_simple_pair_screen.py \
  --input-root warm_start/outputs --seeds 0
```

Once the cat/dog Gaussian seeds finish, plot them with:

```bash
python warm_start/plot_cifar2_full_gaussian.py \
  --input-dir warm_start/outputs/cifar2_cat_dog_full_gaussian \
  --seeds 0 1 2 3 4
```

Once the WikiText seeds finish, plot the intended 800/800 run (not the older
`wikitext2_pilot_hf` or `wikitext2_400_400` run) with:

```bash
python warm_start/plot_wikitext2.py \
  --input-dir warm_start/outputs/wikitext2_800_800 \
  --seeds 0 1 2 3 4
```

Check each `run_config.json` to confirm the actual update counts, half-data
phase length, and evaluation interval. For WikiText these should read 1,600
total updates, 800 half-data updates, and evaluation every 50. For cat/dog,
verify the preparation artifacts and confirm all five model seeds completed
before interpreting the aggregate plot. The unseen-pair screen is exploratory
(one seed per pair); repeat promising pairs with five seeds before drawing
strong conclusions.

#### Accounting update from user — 2026-12-04

The subsequent `sacct` output confirms that unseen-pair array tasks
`3275026_0`–`3275026_9` completed successfully (exit `0:0`); tasks
`3275026_10`–`3275026_12` were running at that snapshot, and the compressed
`3275026_[13+…]` group remained pending. Thus completed pair summaries can be
plotted now, but the screen is not yet complete. The user found summaries for
many pairs under both model roots. A provisional plot can be generated with
`--output-dir warm_start/outputs/cifar2_simple_models/unseen_pair_screen_partial`.

Cat/dog Gaussian training jobs `3275049`–`3275053` all completed successfully
(exit `0:0`, about 30 minutes each). WikiText jobs `3275054`–`3275058` also all
completed successfully (exit `0:0`, about 2 minutes each). Their generated
configs and curves should now be inspected on Izar. Confirm WikiText's saved
configuration reports 1,600 total updates, 800 warm half-data updates, and
`eval_every=50` before plotting. The correct output roots remain
`warm_start/outputs/cifar2_cat_dog_full_gaussian/` and
`warm_start/outputs/wikitext2_800_800/`.

The paired warm-minus-cold held-out metric correction and documentation were
committed as `55ea806` (`Compare warm and cold held-out accuracy by pair`);
the local `main` branch was aligned with `origin/main` at the last check.

### Pair-screen metric clarification — 2026-12-04

The user clarified that the comparison of interest for the unseen-pair screen
is the difference between the final held-out accuracies of the warm-start and
cold-start runs, not the conventional within-run train accuracy minus held-out
accuracy. `plot_cifar2_simple_pair_screen.py` now computes the paired,
per-seed quantity
`warm_start final held-out accuracy - cold_start final held-out accuracy`.
Positive values favor warm-starting; negative values favor cold-starting. The
plot displays both methods' final held-out accuracy and this paired difference,
and writes it to `warm_vs_cold_heldout_accuracy.csv`. The older
`summary_across_unseen_pairs.csv` remains the per-method metric summary. With
the current one-seed screen, the difference is exploratory; promising pairs
should be repeated across five seeds.

#### Queue progress update — 2026-12-04

The user's later `squeue` snapshot shows unseen-pair array tasks
`3275026_10`, `_11`, and `_12` running on nodes `ixl01` and `i15`; the
remaining array work is represented by a compressed pending line whose job ID
was truncated in the pasted output. Refresh with `squeue --array -j 3275026`
to see each task explicitly. The five cat/dog Gaussian jobs (`3275049`–`3275053`)
and five WikiText jobs (`3275054`–`3275058`) no longer appear in `squeue`;
their final states are unknown until checked with `sacct` and their output
files. Completed array tasks may already have per-pair summaries and can be
analyzed before the whole array finishes.

#### Latest accounting results and handoff — 2026-12-04

This update supersedes the earlier queue-state notes above. The user supplied
`sacct` results showing unseen-pair array tasks `3275026_0`–`3275026_9`
completed successfully (exit `0:0`); tasks `_10`–`_12` were running at the
time, and the compressed `_13+` group was pending. The user found summary files
for many pairs under both simple-model output roots. Partial analysis can start
now; the full screen is not complete until every array task finishes.

Cat/dog Gaussian training jobs `3275049`–`3275053` all completed successfully
(exit `0:0`, about 30 minutes each). WikiText jobs `3275054`–`3275058` also all
completed successfully (exit `0:0`, about 2 minutes each). Inspect their
`run_config.json` and curves on Izar. Confirm WikiText used 1,600 total
updates, 800 warm half-data updates, and evaluation every 50 before plotting.
The output roots are `warm_start/outputs/cifar2_cat_dog_full_gaussian/` and
`warm_start/outputs/wikitext2_800_800/`.

The plotter correction uses paired final held-out accuracy delta:
`warm-start held-out accuracy - cold-start held-out accuracy`; positive values
favor warm-starting. It also writes `warm_vs_cold_heldout_accuracy.csv`.
Commit `55ea806` contains the plotter and documentation change; at last check,
local `main` matched `origin/main`. Current tracked file changes from this
handoff are in this experiment log; `.DS_Store` and untracked architecture
diagram artifacts were already present and are unrelated.

Next steps in a new chat: refresh `squeue`/`sacct`; inspect the five cat/dog
Gaussian and five WikiText seed configs/curves; plot them with the commands
above; and create a provisional unseen-pair screen plot for completed pairs.
After all 20 array tasks finish, regenerate the full screen. The pair screen
has one seed per pair, so confirm promising pairs using five seeds.

### WikiText-2 800 + 800 plotting handoff — 2026-12-04

The five-seed run tests whether warming on half of the WikiText-2 training
corpus affects held-out language-model performance at a matched optimizer
budget. For seeds 0–4, the intended schedule is 800 half-data updates then
800 full-data updates for warm start, and 1,600 full-data updates for cold
start. The saved interval field is named `eval_every_updates` and should
equal 50. Slurm accounting supplied by the user reports all five jobs
(`3275054`–`3275058`) completed with exit `0:0`. The seed artifacts are on
Izar and the local workspace has no copy of the 800 + 800 run, so the saved
settings and metrics have yet to be verified.

Use the five-seed plotting command above from the Izar repository root.
The plotter uses the saved warm phase boundary to align the cold curve and
writes `multiseed_metrics.png`, `summary_by_seed.csv`, and
`summary_across_seeds.csv` under
`warm_start/outputs/wikitext2_800_800/multiseed_plot/`. Record the paired
warm-minus-cold validation and official test endpoints when the summaries
are available.

### WikiText-2 1,600 + 1,600 follow-up — 2026-12-04

This follow-up doubles both warm phases to test whether the warm-versus-cold
validation gap persists at a longer training budget. Warm starts with 1,600
updates on half the training corpus, then trains for 1,600 on the full corpus.
Cold trains for 3,200 updates on the full corpus from initialization. Keep the
800 + 800 run's evaluation interval of 50 updates. The command below submits
seed 0. Seeds 1–4 can use the same output root and separate seed directories
for a five-seed comparison.

```bash
cd /home/busato/catastrophic_forgetting
sbatch --export=ALL,SEED=0,TOTAL_UPDATES=3200,HALF_DATA_UPDATES=1600,EVAL_EVERY=50,OUTPUT_DIR=warm_start/outputs/wikitext2_1600_1600 \
  warm_start/run_wikitext2_izar.sh
```

Submission command prepared. Slurm job ID and results are pending.

### Full-covariance Gaussian CIFAR-2 cat versus dog analysis — 2026-12-04

The user identified this completed batch for analysis. The recorded Slurm
accounting shows jobs `3275049`–`3275053` completed with exit `0:0`. The
five expected seed directories are under
`warm_start/outputs/cifar2_cat_dog_full_gaussian/` on Izar. They are absent
locally, and the available SSH session failed authentication. Saved configs,
curves, and endpoints are pending inspection.

The intended ResNet-18 protocol uses one fixed class-conditional Gaussian
generator and fixed synthetic splits across seeds, for CIFAR-10 cat (3) and
dog (5). Warm training runs for 350 epochs on the fixed half and then 350 on
all synthetic training data, with an Adam reset. Cold training runs for 700
epochs on all the synthetic data, giving it more optimizer updates at the
final checkpoint. The plot aligns the starts of full-data training. Compare
paired warm-minus-cold final synthetic held-out accuracy and cross-entropy,
check full synthetic training fit, and report official cat/dog test metrics
as a secondary comparison on real images. Use
`multiseed/summary_by_seed.csv` for paired statistics and
`multiseed/multiseed_metrics.png` for the learning curves.

### Wide ReLU MLP CIFAR-10 class-count sweep — 2026-12-04

The user reported no visible warm-versus-cold held-out accuracy gap for the
full-covariance synthetic cat/dog runs. Exact paired values remain unavailable.
Return to real CIFAR-10 and the original wide ReLU architecture to test how the
warm-versus-cold accuracy difference changes along a nested class sequence.

| Class count | Classes added to the preceding smaller subset |
| --- | --- |
| 2 | Cat, dog |
| 4 | Automobile, truck |
| 6 | Bird, ship |
| 8 | Deer, airplane |
| 10 | Frog, horse |

Cat/dog is the requested binary candidate. Its warm-versus-cold gap under
this wide MLP protocol has yet to be measured. Run seeds 0–4 for each count,
including a fresh 10-class reference. For each seed, build the original fit,
half-fit and held-out index sets before filtering to the selected classes.
This keeps retained images in the same splits at every class count. The MLP
retains two 4,096-unit ReLU hidden layers and uses one output logit per class.

Keep the original architecture-study recipe: Adam at 0.001, batch size 128,
no augmentation, warm 350 half-fit epochs then 350 full-fit epochs with an
Adam reset, and cold 350 full-fit epochs. Report the paired final held-out
accuracy difference (warm minus cold, in percentage points), held-out
cross-entropy difference, and final fit accuracy for both arms. Fewer classes
also mean fewer fit images and optimizer updates per epoch. The comparison
measures this specific nested sequence and fixed-epoch protocol.

The submission script `run_wide_mlp_class_sweep_izar.sh` schedules 25 tasks
with up to five concurrent tasks. Each task runs both arms for one seed and
one class count. Results go under
`warm_start/outputs/architecture_study/wide_relu_mlp/class_sweep/classes_K/seed_XX/`.
After completion, `plot_wide_mlp_class_sweep.py` writes the paired endpoint
CSV and gap figure under that sweep root's `multiseed/` directory. The
experiment is configured and awaiting submission.

### Minimal synthetic Figure 1 follow-up — 2026-12-04

The clearest positive evidence so far is on real CIFAR-10. The reduced ResNet
reached 100% fit accuracy in both arms and showed a seed-0 warm-minus-cold
held-out gap of -1.54 percentage points. The five-seed architecture plots
also visually favored cold start, including the wide ReLU MLP, whose fit
requires checking. In the long CIFAR-10 runs the displayed accuracies drew
close while held-out cross-entropies remained separated. The ten-class
low-rank Gaussian clone showed near-saturated synthetic held-out accuracy and
an advantage for cold in cross-entropy on real held-out images. The
full-covariance binary Gaussian runs gave no clear held-out accuracy gap in
the reviewed or user-reported results. The cat/dog wide-MLP sweep has no
confirmed submission or results in this log.

Proposed next experiment: use balanced XOR labels on a four-mode Gaussian
mixture in two signal coordinates, with independent Gaussian nuisance
features, and a one-hidden-layer ReLU MLP. As a small pilot, try 512 training
examples, 30 nuisance coordinates and width 64. Use a random half of each
training draw for warm-up, reset Adam at the switch, and compare both models
after an equal full-data update budget on the same data and minibatch order.
Use a large independent test draw, plot common full-fit and test accuracy,
and report paired warm-minus-cold test accuracy and fit cross-entropy. Run
five paired seeds initially and confirm a selected setting on fresh draws
and seeds. Extend both full-data trajectories to check persistence.

For mechanism controls, compare a single moment-matched Gaussian per class
against the multimodal generator, and compare the random half with a
class-balanced half that underrepresents one mode per class, holding the
full training and test draws fixed. A linear classifier provides a capacity
control on the synthetic data. The class-balanced mode-skewed split is a
separate intervention and the random-half condition remains the Figure 1
analogue. These are proposed experiments; no synthetic pilot has started.

#### Random-half XOR pilot configured — 2026-12-04

`run_xor_pilot.py` uses 512 training points and 10,000 independently drawn
test points, with equal sample counts per mode. Signal centers are the four
corners (±1, ±1), with isotropic within-mode standard deviation 0.6,
and there are 30 independent standard-normal nuisance features. Opposite
corners share a label. For each seed, the warm subset is a uniform random
half of the training set. Both arms use the same starting weights in a
64-unit ReLU MLP.

The pilot uses Adam at 0.001 and batch size 128. Warm receives 700 half-data
updates, then both arms receive 1,400 full-data updates, with fresh Adam
state and matched full-data minibatch permutations. These correspond to
350 epochs per phase at the configured sizes. Evaluate on the common
full training set and the independent test set every 50 updates and at
phase boundaries. Save curves, configuration with half-set indices,
checkpoints, and paired endpoints. Five seed tasks are configured in
`run_xor_pilot_izar.sh`; outputs are grouped under
`warm_start/outputs/xor_pilot/job_<array_job_id>/seed_XX/`. Pass that job
directory to `plot_xor_pilot.py --input-dir` for the two accuracy panels and
the paired accuracy and cross-entropy CSV. Full-budget Slurm submission and
results are pending.

### Wide ReLU MLP sweep queue snapshot — 2026-12-04

The user's Izar snapshot identifies the submitted 25-task array as
`3275610`. Tasks `3275610_12`–`3275610_14` were running (6 classes,
seeds 2–4), and `3275610_15` was running (8 classes, seed 0). A truncated
pending array entry reported `Resources`; task membership is unconfirmed.
Tasks 0–11 do not appear individually. Check their accounting states and
exit codes with `sacct -X -j 3275610` and verify their saved summaries before
calling them successful. No XOR task appears in the supplied snapshot.

For provisional trajectories, plot each class count with
`plot_architecture_study.py --model wide_relu_mlp --run-tag
class_sweep/classes_K --seeds ...`, using seeds with both `summary.json`
and `curves.csv`. In the array worktree this reads the matching sweep
outputs. The across-class paired gap plotter requires all 25 summaries.

#### First four class counts plotted — 2026-12-04

The user's plotter output reports five seed summaries and curves for each
of 2, 4, 6 and 8 classes. It printed `available_seed_curves.png` under
each `classes_K/` directory in the Izar worktree
`/home/busato/catastrophic_forgetting_class_sweep`. No 10-class plot was
reported. The PNGs are absent from the local Mac workspace. Remote file
visibility and the plotted values are still pending inspection.

#### Slurm accounting reconciliation — 2026-12-04

The user supplied `sacct` output confirming all 20 unseen CIFAR-2 pair-screen
tasks (`3275026_0`–`3275026_19`) and all five random-half XOR pilot seeds
(`3275613_0`–`3275613_4`) completed with exit `0:0`. The full pair screen
covers 41 previously untested pairs, each with both simple models at seed 0.
Aggregate the completed outputs with `plot_cifar2_simple_pair_screen.py`.
The XOR plotter reads the Izar XOR worktree's
`warm_start/outputs/xor_pilot/job_3275613/` and reports paired endpoints.
No metrics from either batch have been reviewed yet.

Wide MLP tasks 0–19 completed with exit `0:0`, covering all five seeds at
2, 4, 6, and 8 classes. For 10 classes, tasks 20–23 were running and task
24 was absent from the supplied accounting output. Confirm all five
10-class summaries before generating the full class-count gap plot.

WikiText jobs `3275054`–`3275058` (800 + 800) were confirmed complete
again. Job `3275609` also completed with exit `0:0` in 3:32. It is the
likely 1,600 + 1,600 follow-up. Verify seed 0's saved configuration under
`warm_start/outputs/wikitext2_1600_1600/` before attributing the job to that
schedule. No other 1,600 + 1,600 seed jobs are identified in this snapshot.

#### XOR, pair screen, and WikiText plots generated — 2026-12-04

The user supplied plotter output for the five-seed XOR pilot. Mean paired
warm-minus-cold held-out accuracy was -0.40 percentage points (sample SD
0.85 pp). This small pilot average is within the across-seed spread. Inspect
the paired endpoints and full-training-set accuracy curves before judging
whether the Figure 1 pattern appears. The figure and CSV are in the Izar
XOR worktree under `warm_start/outputs/xor_pilot/job_3275613/multiseed/`.

The user also reported successful plotting of the unseen CIFAR-2 pair
screen and the WikiText output under `wikitext2_1600_1600` for seed 0.
Their plots are in the main Izar checkout at
`warm_start/outputs/cifar2_simple_models/unseen_pair_screen/unseen_pair_screen.png`
and `warm_start/outputs/wikitext2_1600_1600/multiseed_plot/multiseed_metrics.png`.
The latter's saved schedule and both sets of metrics await review.

### Analysis priorities after the Izar batches — 2026-12-05

The user reports that all queued jobs have finished. In particular, verify the
five saved 10-class summaries in sweep array `3275610` before interpreting
the complete sweep. The new per-seed artifacts have not been inspected here.

1. Start with the XOR pilot's `train_test_accuracy.png` and
   `paired_endpoints.csv`. Compare warm and cold fit accuracy and loss at
   equal full-data updates, then inspect each seed's test accuracy difference
   and whether separation persists through the end of the curves.
2. Generate the full wide-MLP sweep's `heldout_gaps.png` and
   `paired_endpoints.csv`. Compare cat/dog and the 10-class reference, check
   fit within every condition, then inspect how the paired gap varies along
   the nested class sequence. Class composition and the number of updates
   per epoch also change along this sequence.
3. Inspect `warm_vs_cold_heldout_accuracy.csv` from the unseen-pair screen
   for negative warm-minus-cold effects and comparable fit in the underlying
   summaries. Treat the one-seed values as targets for confirmation.
4. Compare WikiText validation cross-entropy, final test cross-entropy, and
   training-monitor fit across the 800 + 800 and 1,600 + 1,600 runs. Use the
   seed-0 comparison across budgets and the five-seed spread within the
   shorter run. Check the saved schedule for the longer run.

#### Missing 10-class endpoint at plotting — 2026-12-05

The aggregate plot on Izar stopped because
`class_sweep/classes_10/seed_00/summary.json` was missing. This proves that
the expected endpoint is unavailable in the sweep worktree. Check Slurm
tasks 20–24 of array `3275610` and their logs for the cause before attributing
a failure or resubmitting. The local plotter now lists missing files in one
pass. Its optional `--allow-incomplete` plots the available paired results
with seed counts and writes under `class_sweep/multiseed_partial/`. The full
comparison still requires all 25 summaries.

#### 10-class checkpoint failure and retry — 2026-12-05

Slurm accounting confirms all five 10-class tasks of array `3275610`
failed with exit `1:0`. Seed 0 completed warm full-data epoch 350, then
failed inside `torch.save` while writing `warm_final.pt` and never wrote
a paired summary. This is consistent with a failed storage write, but the
underlying filesystem cause and the other tasks' stack traces are unverified.
Preserve the failed outputs for inspection and rerun only tasks 20–24.

The runner now accepts `--skip-checkpoints`. Set `SKIP_CHECKPOINTS=1` for
the retry array. This leaves the training schedule, splits, and saved
metrics intact while omitting the three roughly 112 MiB weight files per
seed. Use fresh `classes_10/seed_XX/` directories and retain the original
failure artifacts in a sibling directory. The retry has yet to be submitted.
