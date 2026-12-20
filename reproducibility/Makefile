PYTHON ?= python

MAIN     := $(basename $(notdir $(wildcard main/*.py)))
APPENDIX := $(basename $(notdir $(wildcard appendix/*.py)))
TEXT     := $(basename $(notdir $(wildcard text/*.py)))
ITEMS    := $(MAIN) $(APPENDIX) $(TEXT)

.PHONY: all main appendix text tables figures clean $(ITEMS)

all: $(ITEMS)
main: $(MAIN)
appendix: $(APPENDIX)
text: $(TEXT)
tables: $(filter Table_%,$(ITEMS))
figures: $(filter Figure_%,$(ITEMS))

# One shared render even under make -j. The phony prerequisite forces a fresh
# calculation on each invocation, with no fallback to archived significance tables.
SIM_ITEMS := Figure_1 Figure_2 Figure_B3 Figure_B4 Figure_B5 Figure_B6 Figure_D20 Table_B2 Table_B3
.PHONY: controlled_panels
$(SIM_ITEMS): controlled_panels
$(SIM_ITEMS): export CLING_PREPARED_PANELS = controlled

controlled_panels:
	$(PYTHON) -c 'import paper; paper.build_panels()'

$(MAIN):
	$(PYTHON) main/$@.py
$(APPENDIX):
	$(PYTHON) appendix/$@.py
$(TEXT):
	$(PYTHON) text/$@.py

clean:
	rm -rf output

# No downloads, benchmark refits or cluster access. Self-tests use synthetic inputs. Figure A.2 counts as one item.
EXTERNAL := Figure_5 Figure_C17 Figure_C18
BUNDLED := $(filter-out $(EXTERNAL),$(ITEMS))
.PHONY: check check-gbm check-full
check: export CLING_CHECK_BUNDLE = 1
check: $(BUNDLED)
	$(PYTHON) -I -B workflows/studies/simulations/controlled/refit/selftest.py
	$(PYTHON) -I -B workflows/studies/pbmc/table_c9/aggregate.py selftest
	$(PYTHON) -m pytest -q checks workflows/studies/pbmc/solver
	@echo "Verified $(words $(BUNDLED)) of $(words $(ITEMS)) items with bundled inputs."

# Rebuild the remaining figures directly from the protected GBM analysis.
# A missing fit or annotation is fatal here, even if an old output PDF exists.
check-gbm: export CLING_REQUIRE_GBM = 1
check-gbm: export CLING_CHECK_BUNDLE = 0
check-gbm: $(EXTERNAL)
	@echo "Verified $(words $(EXTERNAL)) GBM figures from the controlled fit and annotations."

check-full: check check-gbm
	@echo "Verified all $(words $(ITEMS)) items with bundled and protected inputs."
