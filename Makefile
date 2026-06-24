# Uses .venv by default (a Pascal cu118 environment; see README). Override with e.g.
# `make smoke PYTHON=python` after activating your own.
PYTHON ?= .venv/bin/python
DATA_DIR ?= data/train
OUTPUT_DIR ?= outputs

.PHONY: setup data test smoke train-frozen train-finetune train-balanced train-logit-adjusted evaluate ablation plots analysis multiseed-train multiseed lr-sweep lr-sensitivity tuned-grid select-tuned balanced-tuned-grid select-balanced-tuned logit-tuned-grid select-logit-tuned parity idblock-train idblock train-crt all all-extended

# Install LIGHT extras only. Install the Pascal cu118 torch/torchvision FIRST (see README).
setup:
	@echo ">> Install the cu118 torch/torchvision FIRST (see README); this installs light extras only."
	$(PYTHON) -m pip install -r requirements.txt

# Verify the dataset is in place; otherwise print download instructions.
data:
	@echo ">> Expected layout: $(DATA_DIR)/<class_name>/<image>.jpg"
	@if [ -d "$(DATA_DIR)" ]; then \
		n=$$(ls "$(DATA_DIR)" | wc -l); \
		if [ "$$n" -eq 121 ]; then \
			printf ">> Found %s with 121 class folders.\n" "$(DATA_DIR)"; \
		else \
			printf ">> WARNING: %s has %s class folders (expected 121).\n" "$(DATA_DIR)" "$$n"; \
		fi; \
	else \
		echo ">> MISSING $(DATA_DIR)."; \
		echo ">> Download (needs a Kaggle API token + accepting the competition rules):"; \
		echo "     kaggle competitions download -c datasciencebowl"; \
		echo ">> then unzip the labeled train images so they live at $(DATA_DIR)/<class>/*.jpg"; \
	fi

# Unit tests (no GPU or data needed; the same suite CI runs).
test:
	$(PYTHON) -m pytest tests/ -q

# 1-epoch subset run to prove end-to-end wiring before the real ablation.
smoke:
	$(PYTHON) train.py --regime finetune --smoke --epochs 1 --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)

train-frozen:
	$(PYTHON) train.py --regime frozen --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)

train-finetune:
	$(PYTHON) train.py --regime finetune --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)

train-balanced:
	$(PYTHON) train.py --regime finetune_balanced --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)

train-logit-adjusted:
	$(PYTHON) train.py --regime finetune_logit_adjusted --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)

evaluate:
	$(PYTHON) evaluate.py --all --output-dir $(OUTPUT_DIR)

ablation:
	$(PYTHON) evaluate.py --ablation --output-dir $(OUTPUT_DIR)

plots:
	$(PYTHON) plots.py --output-dir $(OUTPUT_DIR)

# Extended analysis (no retraining): confusion, per-class F1 deltas, silhouette, Grad-CAM.
analysis:
	$(PYTHON) analysis.py --all --output-dir $(OUTPUT_DIR)

# Multi-seed robustness (opt-in, heavy): train seeds 123,7 for the four core regimes, then aggregate.
multiseed-train:
	@for seed in 123 7; do for r in frozen finetune finetune_balanced finetune_logit_adjusted; do $(PYTHON) train.py --regime $$r --seed $$seed --seed-subdir --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR); done; done

multiseed:
	$(PYTHON) multiseed.py --output-dir $(OUTPUT_DIR)

# "Fine-tuning done properly" (opt-in): val-select LR x weight-decay, then decoupling/cRT.
tuned-grid:
	@for lr in 3e-4 1e-3; do for wd in 1e-4 1e-2; do $(PYTHON) train.py --regime finetune_tuned --lr $$lr --weight-decay $$wd --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)/finetune_tuned_grid/lr$${lr}_wd$${wd}; done; done

select-tuned:
	$(PYTHON) select_best.py --regime finetune_tuned --grid-dir $(OUTPUT_DIR)/finetune_tuned_grid --output-dir $(OUTPUT_DIR)

# Budget parity (claim 2): give the long-tail losses the SAME LR x WD grid finetune_tuned got,
# val-select each, then `make evaluate`. Writes new regimes; the fixed-LR originals are untouched.
balanced-tuned-grid:
	@for lr in 3e-4 1e-3; do for wd in 1e-4 1e-2; do $(PYTHON) train.py --regime finetune_balanced_tuned --lr $$lr --weight-decay $$wd --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)/finetune_balanced_tuned_grid/lr$${lr}_wd$${wd}; done; done

select-balanced-tuned:
	$(PYTHON) select_best.py --regime finetune_balanced_tuned --grid-dir $(OUTPUT_DIR)/finetune_balanced_tuned_grid --output-dir $(OUTPUT_DIR)

logit-tuned-grid:
	@for lr in 3e-4 1e-3; do for wd in 1e-4 1e-2; do $(PYTHON) train.py --regime finetune_logit_adjusted_tuned --lr $$lr --weight-decay $$wd --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)/finetune_logit_adjusted_tuned_grid/lr$${lr}_wd$${wd}; done; done

select-logit-tuned:
	$(PYTHON) select_best.py --regime finetune_logit_adjusted_tuned --grid-dir $(OUTPUT_DIR)/finetune_logit_adjusted_tuned_grid --output-dir $(OUTPUT_DIR)

parity: balanced-tuned-grid select-balanced-tuned logit-tuned-grid select-logit-tuned

# Leakage sensitivity: retrain the core regimes under a within-class ID-block (sequence-disjoint)
# split and evaluate; a macro-F1 drop vs the random split bounds train/test leakage from adjacency.
idblock-train:
	@for r in frozen finetune finetune_balanced; do $(PYTHON) train.py --regime $$r --split-mode id_block --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)/idblock; done

idblock:
	$(PYTHON) evaluate.py --all --split-mode id_block --output-dir $(OUTPUT_DIR)/idblock --results-dir results/idblock

train-crt:
	$(PYTHON) train.py --regime crt --init-from $(OUTPUT_DIR)/finetune_tuned/best.pth --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)

# LR robustness (opt-in): train finetune+balanced at LR x3 and /3 (seed 42), then tabulate.
lr-sweep:
	$(PYTHON) train.py --regime finetune --lr 3e-4 --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)/lrsweep/lr3e-4
	$(PYTHON) train.py --regime finetune_balanced --lr 3e-4 --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)/lrsweep/lr3e-4
	$(PYTHON) train.py --regime finetune --lr 3.3e-5 --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)/lrsweep/lr3.3e-5
	$(PYTHON) train.py --regime finetune_balanced --lr 3.3e-5 --data-dir $(DATA_DIR) --output-dir $(OUTPUT_DIR)/lrsweep/lr3.3e-5

lr-sensitivity:
	$(PYTHON) lr_sensitivity.py --output-dir $(OUTPUT_DIR)

all: smoke train-frozen train-finetune train-balanced evaluate ablation plots analysis

# Full headline reproduction (opt-in, heavy; needs GPU + data). Regenerates every committed
# results/* table and figure: the 8-row ablation (core + logit-adjusted + tuned-grid/cRT +
# budget-matched long-tail), the LR-robustness table, and the ID-block leakage tables.
all-extended:
	$(MAKE) all
	$(MAKE) train-logit-adjusted tuned-grid select-tuned train-crt lr-sweep
	$(MAKE) parity
	$(MAKE) evaluate ablation analysis lr-sensitivity
	$(MAKE) idblock-train idblock
