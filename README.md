# Sonar - Sigmoid Contrastive Concept Alignment

A PyTorch implementation for aligning SigLIP visual embeddings with SONAR text embeddings using sigmoid contrastive learning.

## Overview

This project implements a cross-modal alignment model that projects SigLIP visual features into the SONAR embedding space, enabling semantic similarity matching between images and multilingual text embeddings.

## Features

- **Cross-Modal Alignment**: Aligns SigLIP visual embeddings with SONAR text embeddings
- **Sigmoid Contrastive Loss**: Uses binary cross-entropy with sigmoid activation for contrastive learning
- **Refinement Blocks**: Multi-layer cross-attention and self-attention blocks for feature refinement
- **Streaming Dataset Support**: Efficiently processes large-scale datasets like CC12M
- **WandB Integration**: Built-in support for experiment tracking

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Training

```python
from siglip_sonar_alignment import SIGLIPSOLCMAligner, SIGLIPSOLCMTrainer, create_data_loaders

# Initialize model
model = SIGLIPSOLCMAligner(
    visual_dim=768,
    sonar_dim=1024,
    projection_dim=1024
)

# Create data loaders
train_loader, val_loader = create_data_loaders(...)

# Train
trainer = SIGLIPSOLCMTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader
)
trainer.train(num_epochs=50)
```

### Inference

```python
# Encode image to SONAR space
visual_embedding = model.encode_image(siglip_features)

# Encode text
text_embedding = model.encode_text(sonar_text_features)

# Compute similarity
similarity = model.similarity(visual_embedding, text_embedding)
```

## Model Architecture

The model consists of:
- **Visual Projector**: Projects SigLIP features to a common space
- **Refinement Blocks**: Cross-attention and self-attention layers for alignment
- **Final Projection**: Normalized output for similarity computation

## Requirements

See `requirements.txt` for full list of dependencies.

## License

[Add your license here]

