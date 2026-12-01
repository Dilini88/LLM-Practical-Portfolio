# Lab 04: Fine-Tuning an LLM using LoRA / QLoRA

## 1. Laboratory Session
* **Lab Number:** Lab 04
* **Title:** Fine-Tuning an LLM using LoRA/QLoRA

## 2. Objective
To fine-tune a small instruction-tuned causal language model (`Qwen/Qwen2.5-0.5B-Instruct`) on a custom domain-specific Q&A dataset using 4-bit QLoRA (PEFT) and Hugging Face TRL's `SFTTrainer`, and compare its responses before and after fine-tuning.

## 3. Tasks and Implementation
* **Environment & Hardware:** Verified GPU availability in Google Colab (**NVIDIA Tesla T4** with **14.56 GB VRAM**). A GPU is essential for LLM fine-tuning because transformer training involves massive parallel matrix multiplications and backpropagation across millions of parameters, which would be prohibitively slow on a CPU.
* **Model Selection:** Selected `Qwen/Qwen2.5-0.5B-Instruct` loaded in 4-bit NormalFloat (`nf4`) quantization using `bitsandbytes` to minimize VRAM usage.
* **Custom Dataset:** Created a domain-specific dataset of 30 Q&A pairs for a fictional computer store (**TechZone Computers**) formatted using Qwen's chat template.
* **QLoRA & SFT Setup:** Configured LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) targeting attention projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`). Trained for 10 epochs (80 steps) using `SFTTrainer` with `paged_adamw_8bit`.
* **Code:** Full implementation is available in [`notebooks/Lab04_QLoRA_Fine_Tuning.ipynb`](notebooks/Lab04_QLoRA_Fine_Tuning.ipynb).

## 4. Results and Evidence

### GPU Verification
![GPU Information](screenshots/gpu_info.PNG)

### Original (Base) Model Outputs
Before fine-tuning, the base model refused to answer or stated it had no access to TechZone Computers' policies.
![Base Model Outputs](screenshots/base_model_output.PNG)

### QLoRA Training Loss Progression
Training loss decreased steadily from **3.5484** (Step 5) down to **0.5263** (Step 80) across 10 epochs.
![Training Loss](screenshots/training_loss.PNG)

### Fine-Tuned Model Outputs
After fine-tuning, the model adopted the store assistant persona and answered both seen and unseen (rephrased) questions.
![Fine-Tuned Model Outputs](screenshots/finetuned_model_output.PNG)

## 5. Observations
* **Domain Adaptation:** The base model could not answer any questions about TechZone Computers, whereas the QLoRA fine-tuned model successfully learned the domain style, Colombo 03 location, and exact opening hours (`Monday to Saturday from 9:30 AM to 7:30 PM`).
* **Factual Hallucinations with Small Datasets:** While the model learned the structure and tone well, it exhibited minor factual hallucinations on specific numbers and street names (e.g., outputting *"No. 5, Riverside Road"* instead of *"No. 45, Galle Road"*, *"2-year"* instead of *"3-year"* warranty, and *"10%"* instead of *"5%"* student discount). This demonstrates a key real-world insight: fine-tuning on a small dataset (30 examples) excels at teaching style and format, whereas **RAG (Retrieval-Augmented Generation)** is better suited for strict factual accuracy.
* **Hardware Compatibility:** Encountered a `NotImplementedError` with `BFloat16` and `fp16=True` grad scaling on the Tesla T4 GPU, which was resolved by setting `fp16=False` and `bf16=False` in `SFTConfig`.

## 6. Learning Outcomes
* Learned how to configure 4-bit quantization (`BitsAndBytesConfig`) and LoRA adapters (`PEFT`) to fine-tune an LLM within limited GPU memory (14.56 GB T4).
* Gained hands-on experience formatting instruction datasets and running supervised fine-tuning with TRL's `SFTTrainer`.
* Observed the practical strengths and limitations of QLoRA fine-tuning, particularly the risk of factual hallucinations when injecting new facts via small datasets.
