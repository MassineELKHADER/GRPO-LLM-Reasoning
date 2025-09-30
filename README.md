# GRPO-LLM-Reasoning

Lightweight repo exploring **LLM reasoning** via **Supervised Fine-Tuning (SFT)** followed by **Group Relative Policy Optimization (GRPO)**.  
Model: **SmolLM-135M** • Task: **Leg-counting** (from `reasoning-gym`)

---

## 1) Supervised Fine-Tuning (SFT)

### Setup

1. **Python & deps**
   ```bash
   pip install -r requirements.txt
   ```
2. **Weights & Biases (.env)**
Create a .env at repo root:
   ```bash
    WANDB_API_KEY=your_api_key
    WANDB_PROJECT=grpo-reasoning
   ```
3. **Create clean splits to avoid leakage (SFT vs RL)**
   ```bash
     python make_splits.py
   ```
   This creates a new splits/ folder with JSON files in your working directoru
4. **For the train**
   ```bash
     python -m sft.sft_train
   ```
