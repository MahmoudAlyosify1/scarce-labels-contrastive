# Where Do Scarce Labels Belong?

Code, job files, per-run results and the paper for

> **Where Do Scarce Labels Belong? Evaluating Contrastive Pretraining under Equal Compute and Realistic Label Budgets**
> Mahmoud Alyosify, Mirna Imbabi, Natalie Nashed, Hazem M. Abbas. School of Computing, Queen's University.

The paper is [`paper/Where_Do_Scarce_Labels_Belong.pdf`](paper/Where_Do_Scarce_Labels_Belong.pdf). The checkpoints of all pretraining runs are
archived with the code and results on Zenodo: [doi:10.5281/zenodo.24494137](https://doi.org/10.5281/zenodo.24494137).

## What is here

| folder | content |
|--------|---------|
| `dlt/` | the library: data and labeled subsets, GPU augmentation, the one contrastive loss behind SimCLR, SupCon and SupCon+U, BYOL, SimSiam, cross-entropy, FixMatch, MixMatch, fine-tuning, self-distillation, evaluation (linear probes, kNN, CDNV) |
| `scripts/` | the queue that runs the job files, the fine-tuning recipe search, label-limited re-evaluation, coverage pools, statistics (hierarchical bootstrap, Holm, TOST), and `make_assets.py`, which writes every number, table and figure of the paper |
| `jobs/` | one line per run: the exact arguments of every run in the paper (`phases.txt`, `phases_rev3_*.txt` and `phases_rev4*.txt` list them in order) |
| `results/runs/` | per run: `result.json` (arguments, metrics, curves) and the test-set predictions (`preds.npz`); `_logs/` has the training logs |
| `paper/` | the paper (PDF) |
| `notebooks/` | the whole code in one notebook, organised by pipeline stage (generated, not executed) |

## Reproducing

```bash
pip install -r requirements.txt                 # Python 3.12, CUDA GPU (all results: one NVIDIA A40)
export DLT_DATA=/path/to/data                   # CIFAR-10/100 are downloaded; STL-10 and Tiny-ImageNet: scripts/prepare_*.py
python -m pytest tests                          # GPU augmentation against torchvision

# one run (any line of jobs/*.txt; lines without "-m" are arguments of dlt.train)
python -m dlt.train --name simclr_all_e100_s0 --method simclr --pool all --epochs 100 --seed 0 --ckpt_dir ckpt

# every run of the paper, in order (finished runs are skipped, so the queue can be stopped and restarted)
for ph in jobs/phases.txt jobs/phases_rev3_{grid,pre,r50,stage,hold100}.txt jobs/phases_rev4.txt jobs/phases_rev4_main.txt; do
  bash scripts/run_phases.sh $ph ckpt logs 2
done
python scripts/reeval.py --ckpt_dir ckpt        # label-limited probes and the CDNV split
python scripts/make_assets.py                   # every number, table and figure of the paper -> paper/generated, paper/figures
```

A 9,700-step ResNet-18 contrastive run on CIFAR-10 takes about 12 minutes on an A40; all runs together took
several hundred GPU-hours. `make_assets.py` needs only `results/`, so every number of the paper can be checked
without a GPU.

## License

MIT (see `LICENSE`). CIFAR, STL-10 and Tiny-ImageNet keep their own licenses.
