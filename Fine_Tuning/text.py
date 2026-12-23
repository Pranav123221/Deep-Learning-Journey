Fine-tuning is the step in transfer learning where you unfreeze some or all of a pre-trained model’s weights and train them further on your target dataset—usually at a much lower learning rate—so the backbone adapts to your domain without wiping out what it already learned.

Fine-Tuning Approaches at a Glance


Approach	What Moves	Best For	Key Trade-Off
Feature extraction (warmup)	Only the new task head; backbone frozen	Small datasets, fast baselines	Caps accuracy if the domain differs a lot
Partial fine-tuning	Top/last blocks unfrozen + head	Medium datasets, moderate shift	Needs careful cutoff picking
Full fine-tuning	All weights updated	Large datasets, heavy domain shift	Highest compute & overfitting risk
PEFT / LoRA	Small trainable adapters/low-rank matrices	Large LLMs / diffusion models with tight VRAM	Extra setup; slight gap vs. full tuning on some tasks
