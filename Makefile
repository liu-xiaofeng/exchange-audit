# The analysis of the paper, in order. `make help` lists the steps.
#
#   make paper                 figures, tables and the Source Data workbook from results/ (no individual-level data needed)
#   make data                  everything else, from the source files (see docs/data.md), step by step
#   make fit
#   make audit
#
# Individual-level files live in $EXCHANGE_AUDIT_DATA (default: data/).

PYTHON ?= python
DEVICE ?= cuda:0
DRAWS  ?= 2000
SOLVED ?= $(CURDIR)/data_solved

PUBLIC := support2 gusto diabetes nhanes meps
TASKS  := nacc_dem nacc_faq a4_amyloid ideas_amyloid habshd_amyloid nhanes_mort support_mort gusto_mort diab_readmit meps_admit
UNITS  := nacc_dem nacc_faq ideas_amyloid gusto_mort nhanes_mort meps_admit
MODELS := logistic logistic_rcs boost boost_cv resnet transformer tabicl

FIGURES := draw one_replacement capture_differences auc paired_results intervals added_predictors simulation
ACROSS  := separate_units cross_method intervals redrawn_centers yields refit_groups capacity_curve added_predictors boosting_rows candidate_pool pool_recurrence sources pairs_of_lists pairs_with_shared_places three_lists describe
MEPS    := panel24 training_outcome periods checks places_of_women sex_and_age same_people sensitivity time_window separate_lists recurring_by_reason later_window window_pairs july scoring_order group_pairs

.PHONY: help test paper figures tables data fit audit audit-tasks audit-across audit-meps simulation solved verify

help:            ## show the steps
	@grep -E '^[a-z-]+: .*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 14

test:            ## unit tests, and the main numbers of the paper recomputed from results/
	$(PYTHON) -m unittest discover -s tests

# ---- from the released tables ------------------------------------------------------------------------------------
paper: figures tables ## figures, tables and Source_Data.xlsx, written to output/

figures: $(FIGURES:%=figure-%) ## the figures
figure-%:
	$(PYTHON) -m study.figures.$*

tables:          ## LaTeX tables and Source_Data.xlsx
	$(PYTHON) -m study.report.tables
	$(PYTHON) -m study.report.source_data

# ---- from the source files ---------------------------------------------------------------------------------------
data: $(PUBLIC:%=data-%) ## download the 5 public sources and build their task files
	$(PYTHON) -m study.tasks.meps_reasons
	$(PYTHON) -m study.tasks.meps_panel24
	$(PYTHON) -m study.meps.definitions
	$(PYTHON) -m study.tasks.diabetes_selection
data-%:
	$(PYTHON) -m study.tasks.$*

fit: $(TASKS:%=fit-%) $(UNITS:%=units-%) ## fit every model (GPU)
	$(PYTHON) -m study.models.fit --task meps_other --device $(DEVICE) --models $(filter-out boost_cv,$(MODELS)) --sets full --no-refits
	$(PYTHON) -m study.audit.redrawn_centers --fit --device $(DEVICE)
	$(PYTHON) -m study.audit.pool_recurrence --fit --device $(DEVICE)
	$(PYTHON) -m study.meps.panel24 --fit --device $(DEVICE)
	$(PYTHON) -m study.meps.panel24_alone --target any --device $(DEVICE)
	$(PYTHON) -m study.meps.panel24_alone --target other --device $(DEVICE)
	$(PYTHON) -m study.meps.refit --what era --device $(DEVICE)
	$(PYTHON) -m study.meps.refit --what noexp --device $(DEVICE)
	for o in year after late; do $(PYTHON) -m study.meps.later_window --fit --outcome $$o --device $(DEVICE) || exit 1; done
	$(PYTHON) -m study.meps.july --fit --device $(DEVICE)
	$(PYTHON) -m study.meps.scoring_order --fit --device $(DEVICE)
fit-%:
	$(PYTHON) -m study.models.fit --task $* --device $(DEVICE) --models $(MODELS)
	$(PYTHON) -m study.models.fit_halves --task $* --device $(DEVICE)
units-%:
	$(PYTHON) -m study.models.fit_halves --by-unit --task $* --device $(DEVICE)

audit:           ## audit the fitted models and write results/
	$(MAKE) audit-tasks
	$(PYTHON) -m study.audit.replacement --combine-only
	$(PYTHON) -m study.audit.recurrence --combine-only
	$(PYTHON) -m study.audit.pooling
	$(MAKE) audit-across audit-meps simulation

audit-tasks: $(TASKS:%=audit-replacement-%) $(TASKS:%=audit-recurrence-%)
audit-replacement-%:
	$(PYTHON) -m study.audit.replacement --tasks $* --draws $(DRAWS) --no-combine
audit-recurrence-%:
	$(PYTHON) -m study.audit.recurrence --tasks $* --no-combine

audit-across: $(ACROSS:%=across-%)
across-%:
	$(PYTHON) -m study.audit.$* $(if $(filter candidate_pool,$*),--device $(DEVICE))

audit-meps: $(MEPS:%=meps-%)
meps-%:
	$(PYTHON) -m study.meps.$*

# these compare their numbers with a table that another step writes
across-pairs_of_lists meps-recurring_by_reason meps-scoring_order: across-intervals
across-pairs_with_shared_places across-three_lists: across-pairs_of_lists
meps-group_pairs: meps-same_people
meps-window_pairs: meps-later_window

simulation:      ## the 2 simulations (no data)
	$(PYTHON) -m study.simulation.preference
	$(PYTHON) -m study.simulation.precision

solved:          ## everything again with the regressions solved to convergence, in a second data folder
	$(PYTHON) -m study.models.solved_folder --to $(SOLVED)
	EXCHANGE_AUDIT_SOLVED=1 EXCHANGE_AUDIT_DATA=$(SOLVED) EXCHANGE_AUDIT_RESULTS=$(SOLVED)/results $(MAKE) fit
	EXCHANGE_AUDIT_SOLVED=1 EXCHANGE_AUDIT_DATA=$(SOLVED) EXCHANGE_AUDIT_RESULTS=$(SOLVED)/results $(MAKE) audit
	$(PYTHON) -m study.models.solved_folder --to $(SOLVED) --check
	$(PYTHON) -m study.audit.convergence --data $(SOLVED) --results $(SOLVED)/results

verify:          ## the stored comparisons against exact rational arithmetic
	$(PYTHON) -m study.audit.verify
