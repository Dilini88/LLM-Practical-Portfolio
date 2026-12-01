# Lab 03: Developing a Tiny Transformer Language Model

## 1. Laboratory Session
* **Lab Number:** Lab 03
* **Title:** Developing a Tiny Transformer Language Model

## 2. Objective
To build, train, evaluate, and experiment with a character-level Tiny Transformer language model from scratch using PyTorch on the `roneneldan/TinyStories` dataset for next-token prediction and story generation.

## 3. Tasks and Implementation
* **Dataset:** Loaded a subset of 1,500 stories from the Hugging Face `roneneldan/TinyStories` dataset and explored story lengths and structure.
* **Preprocessing & Data Prep:** Applied character-level tokenization and created input/target sequences with a context window (`block_size = 128`) split into 90% training and 10% validation sets.
* **Architecture:** Built a decoder-only Transformer (`TinyTransformerLM`) with token embeddings, positional embeddings, causal masked multi-head self-attention, feed-forward layers (GELU), residual connections, and layer normalization.
* **Training & Optimization:** Trained using Cross-Entropy Loss and the AdamW optimizer on a T4 GPU, tracking training and validation loss across epochs.
* **Experimentation & Saving:** Compared a baseline configuration (`3 layers, 4 heads, 15 epochs`) against a deeper configuration (`4 layers, 4 heads, 20 epochs`) and saved the trained model weights and configuration (`tiny_transformer_model.pt`).
* **Code:** Full implementation is available in [`notebooks/Lab03_Tiny_Transformer.ipynb`](notebooks/Lab03_Tiny_Transformer.ipynb).

## 4. Results and Evidence

### Model Comparison Summary
| Setting | Parameters | Epochs | Final Train Loss | Final Val Loss | Validation Perplexity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`n_layer=3, n_head=4`)** | 0.63M | 15 | 1.0154 | 1.0366 | 2.82 |
| **Experiment (`n_layer=4, n_head=4`)** | 0.83M | 20 | 0.9181 | 0.9766 | 2.66 |

### Baseline Model: Training & Validation Loss Curve
![Baseline Loss Curve](results/loss_curve.PNG)

### Baseline Model: Generated Story
![Baseline Generated Story](results/generated_story.PNG)

### Experiment Model (4 Layers, 20 Epochs): Loss Curve & Perplexity
![Experiment Loss Curve](results/experiment_results1.PNG)

### Experiment Model: Generated Story
![Experiment Generated Story](results/experiment_results2.PNG)

## 5. Observations
* **Steady Convergence:** In both runs, training and validation loss decreased smoothly from ~2.15 down to ~1.0 without severe overfitting, showing that dropout, pre-layer normalization, and residual connections stabilized training.
* **Impact of Depth & Epochs:** Increasing the model size from 0.63M to 0.83M parameters (4 layers) and training for 20 epochs reduced validation loss from `1.0366` to `0.9766` and improved perplexity from `2.82` to `2.66`.
* **Generation Quality:** The baseline model produced occasional invented words (e.g., *"sheeded"*, *"squeens"*), whereas the 4-layer experiment model produced noticeably cleaner spelling and more natural opening sentences (e.g., *"Once upon a time, there was a little girl named Lily. She loved to play with her toys..."*), though long-range plot coherence remained limited due to the small character-level context window.

## 6. Learning Outcomes
* Understood the internal mechanics of a decoder-only Transformer, including causal masked self-attention and positional embeddings.
* Gained hands-on experience implementing next-token prediction, evaluating models with cross-entropy loss and perplexity, and generating text autoregressively.
* Observed directly how scaling model depth and training epochs improves perplexity and text fluency.
