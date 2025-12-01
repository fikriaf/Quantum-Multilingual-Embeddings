# Quantum-Inspired Multilingual Semantic Embeddings

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PennyLane](https://img.shields.io/badge/PennyLane-Quantum-blueviolet.svg)](https://pennylane.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-success.svg)]()

A complete implementation of hybrid quantum-classical neural networks for multilingual semantic similarity tasks using variational quantum circuits.

## Overview

This project implements a research-grade pipeline combining classical transformer models with quantum computing for natural language processing. The system uses real benchmark datasets, pre-trained language models, and actual quantum circuit simulation to explore quantum-enhanced semantic embeddings.

### Key Features

- **Hybrid Architecture**: Classical transformers + Variational quantum circuits
- **Real Data**: STS-B Multilingual benchmark dataset
- **Quantum Simulation**: PennyLane with angle encoding
- **Complete Pipeline**: Data loading, embedding extraction, quantum encoding, training, evaluation
- **Reproducible**: All experiments use fixed random seeds

## Architecture

```
Text Input → Transformer Embeddings → PCA Reduction → Quantum Encoding
                                                            ↓
Results ← Evaluation ← Classical Post-processing ← Variational Circuit
```

### Components

1. **Classical Pipeline**
   - Model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
   - Embedding dimension: 384
   - Normalization: L2

2. **Quantum Pipeline**
   - Dimensionality reduction: PCA (384 → 8 dimensions)
   - Encoding: Angle encoding
   - Circuit: 8 qubits, 2 variational layers, 32 parameters
   - Gates: RY, RZ rotations + CNOT entanglement

## Results

### Performance Metrics

| Model | Pearson Correlation | RMSE |
|-------|-------------------|------|
| Classical Baseline | 0.9288 | 0.4213 |
| Quantum Model | 0.5868 | 0.4645 |

**Training Configuration:**
- Dataset: 80 training samples, 20 test samples
- Epochs: 50
- Learning rate: 0.05
- Optimizer: Gradient descent

### Visualizations

#### Embedding Space Reduction
![Embedding Space](output/Reduce%20Embedding%20Space.png)

*t-SNE visualization of reduced embedding space showing semantic clustering*

#### Classical Model Performance
![Classical Model](output/Classical_Model%20Pearson.png)

*Classical baseline achieves 0.93 Pearson correlation*

#### Quantum Model Performance
![Quantum Model](output/Quantum_Model%20Pearson.png)

*Quantum model achieves 0.59 Pearson correlation with room for improvement*

#### Training Curves
![Training Curves](output/Training%20Curve.png)

*Loss convergence over 50 training epochs*

## Installation

### Requirements

```bash
pip install pennylane transformers datasets torch scikit-learn matplotlib seaborn scipy
```

### Quick Start

**Option 1: Jupyter Notebook**
```bash
jupyter notebook quantum-nlp-embeddings.ipynb
```

**Option 2: Python Script**
```bash
python quantum_nlp_complete.py
```

**Option 3: Kaggle**
1. Upload `Quantum_NLP_Complete.ipynb` to Kaggle
2. Enable GPU accelerator
3. Run all cells

## Project Structure

```
.
├── quantum-nlp-embeddings.ipynb    # Main notebook with results
├── Quantum_NLP_Complete.ipynb      # Clean notebook for execution
├── quantum_nlp_complete.py         # Python script version
├── output/                         # Generated visualizations
│   ├── Classical_Model Pearson.png
│   ├── Quantum_Model Pearson.png
│   ├── Reduce Embedding Space.png
│   └── Training Curve.png
├── RESULTS_SUMMARY.md              # Detailed analysis
├── README.md                       # This file
└── .kiro/specs/                    # Requirements and design docs
    ├── requirements.md
    ├── design.md
    └── tasks.md
```

## Implementation Details

### Dataset

- **Source**: STS-B Multilingual Benchmark
- **Task**: Semantic textual similarity
- **Language**: English
- **Samples**: 500 total (80 train, 20 test)

### Quantum Circuit Design

**Angle Encoding:**
```
|ψ⟩ = ⊗ᵢ RY(πxᵢ)|0⟩
```

**Variational Layers:**
- Layer 1: RY(θ) rotations on all qubits
- Entanglement: CNOT ladder
- Layer 2: RZ(φ) rotations on all qubits
- Measurement: Pauli-Z expectation values

### Training Strategy

- **Gradient Estimation**: Finite differences
- **Loss Function**: Mean Squared Error (MSE)
- **Early Stopping**: Patience of 10 epochs
- **Gradient Clipping**: Max norm 1.0

## Analysis

### Why Classical Outperforms Quantum

1. **Pre-training Advantage**: Classical model trained on billions of tokens
2. **Dimensionality**: 384-dim embeddings vs 8-dim quantum encoding
3. **Simulator Limitations**: No quantum advantage on classical hardware
4. **Training Constraints**: Limited epochs and gradient estimation

### Quantum Model Learning Evidence

- Pearson 0.59 significantly better than random baseline (0.0)
- Validation loss decreased consistently during training
- No gradient vanishing or divergence issues
- Performance improved from 0.57 to 0.59 with more epochs

## Future Improvements

### Short-term
- Increase training epochs (50 → 100+)
- Larger training set (80 → 500+ samples)
- Full gradient estimation (all 32 parameters)
- Hyperparameter tuning (learning rate, batch size)

### Medium-term
- Deeper circuits (2 → 4-6 layers)
- More qubits (8 → 12-16)
- Alternative entanglement patterns
- Hybrid classical-quantum layers

### Long-term
- Quantum kernel methods
- Amplitude encoding
- Real quantum hardware execution
- Multi-language evaluation

## Data Integrity

All experiments use:
- Real embeddings from pre-trained transformers
- Real data from STS-B benchmark
- Actual quantum circuit execution on PennyLane simulator
- No synthetic data, random tensors, or fabricated results

## Reproducibility

**Random Seeds:**
- NumPy: 42
- PyTorch: 42
- All stochastic operations seeded

**Environment:**
- Python 3.8+
- CUDA-capable GPU (optional, CPU supported)
- 16GB RAM recommended

## Citation

```bibtex
@software{quantum_nlp_embeddings_2024,
  title={Quantum-Inspired Multilingual Semantic Embeddings using Hybrid Variational Quantum Circuits},
  author={Your Name},
  year={2024},
  note={Implementation for Kaggle/Jupyter Environment}
}
```

## License

MIT License - See LICENSE file for details

## Acknowledgments

- **Dataset**: STS-B Multilingual Benchmark
- **Model**: sentence-transformers by UKPLab
- **Quantum Framework**: PennyLane by Xanadu
- **Transformers**: HuggingFace Transformers library

## References

1. Schuld, M., & Petruccione, F. (2021). Machine Learning with Quantum Computers. Springer.
2. Biamonte, J., et al. (2017). Quantum machine learning. Nature, 549(7671), 195-202.
3. Cer, D., et al. (2017). SemEval-2017 Task 1: Semantic Textual Similarity. SemEval@ACL.

---

**Status**: All 14 tasks completed successfully

**Contact**: For questions or collaboration, please open an issue.
