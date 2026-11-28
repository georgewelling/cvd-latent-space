# CVD latent space

MEng research project (King's College London). Can the latent space of a medical language model (MedGemma) be organised into distinct regions for four cardiovascular diseases: atrial fibrillation, heart failure, myocardial infarction and stroke?

## Plan

- [x] Build a DuckDB database from MIMIC-IV hosp
- [x] Write each hospital stay as a short masked text
- [x] Split patients into train, validation and test
- [x] Embed stays with base MedGemma
- [x] Fine-tune with LoRA so each disease gets its own region
- [ ] Plots of the regions
- [ ] Place pre-diagnosis stays relative to the regions
- [ ] Predict paths between stays (JEPA)

Experiments go on their own branch and are merged into `main` only if they work.

## Data

MIMIC-IV is credentialed data from PhysioNet. No data, derived text, vectors or model weights are kept in this repository.
