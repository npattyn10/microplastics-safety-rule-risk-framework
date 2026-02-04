# Microplastics Safety-Rule Risk Framework

This repository contains the Python implementation of the analytical framework by Lichtenberg and Zilbermann (1988) that was
examined in my master's thesis on the regulation of environmental health risks
from microplastics.

The model implements a probabilistic safety-rule approach under uncertainty,
following the environmental economics literature. 
The implementation is located in the `repo/` directory.


## Repository structure
- `model.py`  
  Core model implementation (risk aggregation, safety rule, optimization).

- `make_tables.py`  
  Script to reproduce all tabular results reported in the thesis.

- `outputs/tables/`  
  Generated tables (CSV and Excel).

## Reproducibility
All tables can be reproduced by running:

```bash
python make_tables.py
