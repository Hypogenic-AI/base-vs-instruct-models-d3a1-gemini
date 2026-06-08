# Literature Review: Base vs. Instruct Model Divergence

## Research Area Overview
The transition from base Large Language Models (LLMs) to instruction-tuned (instruct) models involves Supervised Fine-Tuning (SFT) and often Reinforcement Learning from Human Feedback (RLHF). Recent research explores whether this process adds new capabilities or merely "unlocks" existing ones by teaching the model a specific conversational style.

## Key Papers

### 1. The Unlocking Spell on Base LLMs (Lin et al., 2024)
- **Contribution**: Introduces URIAL (Untuned LLMs with Restyled In-context ALignment).
- **Findings**: Base and instruct models share top-ranked tokens on the majority of positions. Distribution shifts occur mostly with **stylistic tokens** (discourse markers, safety disclaimers). Direct evidence that alignment is "superficial" and knowledge resides in the base model.
- **Relevance**: Suggests that predicting divergence could focus on identifying "style-switching" tokens.

### 2. Divergent Token Metrics (Deiseroth et al., 2024)
- **Contribution**: Introduces **First Divergent Token Metric (FDTM)** and **Share of Divergent Tokens Metric (SDTM)**.
- **Findings**: Perplexity and standard benchmarks are too coarse to capture subtle generation degradations. DTMs provide a more granular view of how compressed models diverge from originals.
- **Relevance**: Provides formal metrics for token-level divergence that can be adapted to compare base vs. instruct models.

### 3. LIMA: Less Is More for Alignment (Zhou et al., 2023)
- **Findings**: A model's knowledge is almost entirely learned during pre-training, and alignment only teaches it which sub-distribution of formats to use when interacting with users.
- **Relevance**: Supports the "superficial alignment" hypothesis.

### 4. The False Promise of Imitating Proprietary LLMs (Gudibande et al., 2023)
- **Findings**: Fine-tuning a weaker base model on outputs from a stronger model (e.g., GPT-4) improves style but does not bridge the gap in factuality or reasoning.
- **Relevance**: Highlights the gap between stylistic alignment and capability acquisition.

## Common Methodologies
- **Logit Analysis**: Comparing the probability distributions ($P_{base}$ vs $P_{instruct}$) at each token.
- **KL Divergence**: Measuring the information gain/loss between base and instruct distributions.
- **First Divergent Token**: Identifying the exact position where the greedy decode of two models first differs.

## Recommended Metrics
- **KL Divergence per token**: $D_{KL}(P_{instruct} || P_{base})$.
- **Top-k overlap**: Intersection of top-$k$ tokens between models.
- **Probability mass shift**: Change in probability assigned to the ground truth token or the top-1 token of the other model.

## Recommendations for Our Experiment
1.  **Divergence Predictor**: Train a small model (or use a layer of the base model) to predict the KL divergence between base and instruct models at each token.
2.  **Failure Analysis**: Identify tokens where the predictor fails (e.g., predicted low divergence but observed high divergence). These "surprising" tokens likely represent critical decision points where instruction tuning significantly alters the model's logic or style.
3.  **Task Comparison**: Compare divergence patterns on "Stylistic Tasks" (Chat) vs "Capability Tasks" (GSM8K). We expect higher, more predictable divergence in stylistic tasks.
