NTGL-CDA
Official implementation of NTGL-CDA: Joint Modeling of Relational Interactions and Global Low-Rank Structure for circRNA–Disease Association Prediction.

NTGL-CDA is a circRNA–disease association prediction framework that uses only known circRNA–disease associations as input and jointly models relational interactions and global low-rank structure. It does not require circRNA sequences, disease semantic information, functional similarities, or other external biological information.

一、Overview

NTGL-CDA consists of two complementary modeling branches:

RRIM (Relational Representation and Interaction Modeling)
  Performs association-constrained bidirectional information propagation through ACBA (Association-Constrained Bidirectional Attention), where information is propagated only along visible training associations. Based on the resulting relation-enhanced representations, NTI (Neural Tensor Interaction) models candidate circRNA–disease pairs through multichannel bilinear interactions.

GLM (Global Low-Rank Modeling)
  Captures matrix-level global low-rank structure from the current training association matrix using trainable low-rank factors initialized by truncated singular value decomposition (SVD).

The predictions from RRIM and GLM are integrated through bounded score fusion, enabling relational interaction information and global low-rank structural information to complement each other while controlling their relative contributions.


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
  --output results/ntgl_cda 
 
CUDA is used automatically when available. Add `--cpu` to run on CPU.


