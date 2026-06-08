# Research Plan: What's surprisingly different between base and instruct models?

## Motivation & Novelty Assessment

### Why This Research Matters
Large Language Models undergo Instruction Fine-Tuning (IFT) and RLHF to become "Instruct" models. Understanding exactly how these processes change the model's internal probability distribution is vital for alignment research. If we can distinguish between "predictable" stylistic shifts and "surprising" logic/knowledge shifts, we can better understand what alignment actually does to a model's capabilities.

### Gap in Existing Work
Existing work like Lin et al. (2024) suggests alignment is mostly stylistic. Others like Deiseroth et al. (2024) define divergence metrics. However, there is no systematic study on the *predictability* of this divergence. By training a model to predict divergence from internal activations, we can identify "outlier" tokens where the instruct model behaves in a way that isn't just a linear or simple transformation of the base model's state.

### Our Novel Contribution
We introduce a "Divergence Predictor" framework. By analyzing the residuals of this predictor, we isolate tokens where the Instruct tuning has made "surprising" decisions. This provides a new lens to view model alignment: as a delta that is mostly predictable, with high-signal "surprises" at critical points.

### Experiment Justification
- **Experiment 1: Baseline Divergence Collection**: We need to establish the ground truth KL divergence between Llama-3-8B and Llama-3-8B-Instruct on diverse prompts.
- **Experiment 2: Training a Divergence Predictor**: We will train a simple regressor (MLP) on the hidden states of the base model to predict the KL divergence at each token.
- **Experiment 3: Surprise Analysis**: We will identify tokens with the highest prediction error (residuals). We will then categorize these tokens (e.g., facts, logic, safety, style) to see where the Instruct model is most "unpredictably" different.

## Research Question
Where does an instruct model diverge most unpredictably from its base model, and what do these "surprising" divergences represent?

## Hypothesis Decomposition
1. **Predictable Divergence**: Most KL divergence between base and instruct models can be predicted from the base model's internal activations (representing stylistic shifts).
2. **Surprising Divergence**: High prediction errors (residuals) will correlate with specific types of content, such as safety refusals, reasoning steps, or fact correction.

## Proposed Methodology

### Approach
1. **Model Selection**: Llama-3-8B and Llama-3-8B-Instruct.
2. **Datasets**: 
   - `alpaca_sample.json` (General instructions)
   - `gsm8k_sample.json` (Math/Reasoning)
3. **KL Calculation**: At each token position $t$, compute $D_{KL}(P_{instruct}^{(t)} || P_{base}^{(t)})$.
4. **Predictor Training**: 
   - Input: Hidden states from an intermediate layer of the base model (e.g., layer 16 or 32).
   - Target: KL divergence value.
   - Model: 2-layer MLP.

### Experimental Steps
1. **Data Collection**: Run both models on prompts, extract hidden states and full logit distributions.
2. **Pre-processing**: Align tokens and calculate KL.
3. **Training**: Train the MLP regressor.
4. **Analysis**: Extract top-k highest error tokens and visualize/analyze their context.

### Baselines
- **Mean Predictor**: A baseline that always predicts the average KL.
- **Top-1 Shift**: Comparing just the change in the most likely token (simpler metric than KL).

### Evaluation Metrics
- **Mean Squared Error (MSE)**: For the predictor's performance.
- **R-squared**: To see how much variance in divergence is explained by the base model's state.
- **Categorical Accuracy**: If we label the high-error tokens, how consistently do they fall into certain categories?

## Expected Outcomes
- We expect the predictor to be fairly accurate (R^2 > 0.5), confirming that much of alignment is a "predictable" shift in style.
- We expect "surprises" (high MSE) to occur at:
  - Safety-related tokens (refusals).
  - Chain-of-thought "reasoning" tokens in GSM8K.
  - Sentence-starting tokens where the Instruct model enforces a specific template.

## Potential Challenges
- **Memory**: Keeping track of full logit distributions (32k+ tokens) is memory-intensive. I will use a restricted vocabulary (top-k) or compute KL on the fly.
- **Alignment**: Different models might tokenize differently if they have different vocabularies, but Llama-3-8B and Llama-3-8B-Instruct share the same tokenizer.

## Success Criteria
- Successful training of a KL predictor with significantly better performance than a mean-baseline.
- Identification of a clear set of "surprising" tokens that can be qualitatively or quantitatively distinguished from "predictable" tokens.
