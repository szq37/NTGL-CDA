NTGL-CDA

Official implementation of NTGL-CDA, a circRNA–disease association prediction framework using neural tensor interaction and global low-rank modeling.

NTGL-CDA uses only known circRNA–disease associations as input. It does not require circRNA sequences, disease semantic information, functional similarities, or other external biological features.

一、Overview

NTGL-CDA contains two complementary modeling branches:

- RRIM (Relational Representation and Interaction Modeling)
  Uses association-constrained bidirectional attention (ACBA) to propagate information only along visible training associations, followed by neural tensor interaction (NTI) to model candidate circRNA–disease pairs.

- GLM (Global Low-Rank Modeling)  
  Learns matrix-level latent structure from the training association matrix using SVD-initialized trainable low-rank factors.

The outputs of the two branches are combined through bounded score fusion to obtain the final prediction.

二、Data

Three public benchmark datasets are used in this study:

- Dataset1: derived from CircR2Disease (Fan et al., 2018)
- Dataset2: derived from CircR2Cancer (Lan et al., 2020)
- Dataset3: derived from circRNADisease (Zhao et al., 2018)

Each dataset is represented as a binary circRNA–disease association matrix:

- rows: circRNAs
- columns: diseases
- `1`: known association
- `0`: unknown association

三、Requirements

The code was tested with:

- Python 3.8
- NumPy 1.23.5
- scikit-learn 1.2.2
- PyTorch 1.13.1
- CUDA 11.7 (optional, for GPU acceleration)

Install the required packages with:

```bash
pip install -r requirements.txt
```

四、Running NTGL-CDA

Run the model from the repository root:

```bash
python train_ntgl_cda.py \
  --matrix /path/to/association_matrix.csv \
  --output results/ntgl_cda \
 
CUDA is used automatically when available. Add `--cpu` to run on CPU.


