"""
ScanSentinel — POC Dataset Sampling Process & Checklist
=======================================================
Purpose:
  Reference documentation module recording how the 1,200-image stratified
  POC dataset workflow starts, executes, and verifies across quality tiers
  (Good/accepted, Usable, Reject) and disease severity grades.

Process Steps:
  1. Locate the extracted dataset folder (e.g., Downloads/archive) and confirm
     available CSV labels or class folders.
  2. Clear any prior sampled files from data/processed/poc_images and
     data/processed/splits before starting a fresh run.
  3. Execute the stratified sampling script targeting 1,200 images with a
     fixed random seed for reproducibility.
  4. Verify image counts, stratum distribution, and generated CSV/JSON
     manifests before starting model or pipeline experiments.

Checklist:
  [ ] Virtual environment (.venv311) activated in the repository root
  [ ] Raw source directory verified and excluded from Git tracking
  [ ] Output folders cleaned before re-sampling
  [ ] Exact 1,200-image cap and class/quality coverage confirmed
  [ ] Changes staged and pushed to the Git repository
"""

DOC_SUMMARY = __doc__.strip()

if __name__ == "__main__":
    print(DOC_SUMMARY)
