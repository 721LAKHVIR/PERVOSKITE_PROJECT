# Perovskite Diffusion Generation Pipeline

This repository contains a PyTorch-based perovskite material generation workflow.

## What it does
- Downloads an open-source perovskite dataset from GitHub
- Loads perovskite composition records and encodes A/B/X site chemistry
- Trains a simple diffusion model on composition vectors
- Samples hypothetical new perovskite formulas
- Filters candidates by Goldschmidt tolerance factor

## Files
- `perovskite_diffusion_pipeline.py` - full pipeline script
- `requirements.txt` - Python packages required
- `generated_perovskite_candidates.csv` - output candidate formulas produced by the run
- `data/Perovskite_database_content_all_data.csv` - source dataset downloaded from GitHub

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   python3 perovskite_diffusion_pipeline.py
   ```

## Result
- The generated candidate formulas are saved to `generated_perovskite_candidates.csv`.
- The current run produced one filtered candidate with a tolerance factor within the stability range.

## Notes
- The model operates on compositional vectors derived from A/B/C site occupancies.
- Candidate screening uses Goldschmidt tolerance factor plus a cost-effective proxy score based on element cost and toxicity.
- This pipeline can be extended with additional filters (bandgap, stability, lead-free preference, crystal symmetry, DFT formation energy, etc.).
