# Research Report: Surprising Divergences Between Base and Instruct Models

## 1. Executive Summary
This research investigates the token-by-token divergence between base and instruct models using a "Divergence Predictor" framework. By training a model to predict KL divergence from internal activations, we isolated "surprising" tokens where the instruct model's shift in distribution is not easily explained by its base state. Our key finding is that reasoning tasks (GSM8K) exhibit significantly higher and more unpredictable divergence than stylistic tasks (Alpaca). These "surprises" often occur at critical reasoning steps or when specific problem constraints are defined, suggesting that instruction tuning alters these core processes in ways that go beyond mere stylistic alignment.

## 2. Research Question & Motivation
- **Research Question**: Where does an instruct model diverge most unpredictably from its base model, and what do these "surprising" divergences represent?
- **Motivation**: Instruction tuning is often described as a "superficial" process that primarily alters style. However, if some divergences are unpredictable, it suggests deeper changes in how the model processes specific types of information (e.g., logic, math, safety). Identifying these points helps us understand the true impact of alignment.

## 3. Methodology
- **Models**: `Qwen/Qwen2.5-1.5B` (Base) and `Qwen/Qwen2.5-1.5B-Instruct`.
- **Datasets**: 
  - Alpaca (15 samples) - Representative of stylistic instruction following.
  - GSM8K (15 samples) - Representative of mathematical reasoning.
- **Metric**: Token-level KL Divergence $D_{KL}(P_{instruct} || P_{base})$.
- **Divergence Predictor**: A 2-layer MLP (hidden dim 512) trained on hidden states from layer 14 of the base model to predict the KL divergence at each token.
- **Surprise Analysis**: Defined as the residual $| \text{observed KL} - \text{predicted KL} |$.

## 4. Results

### Predictor Performance
- **Test MSE**: 0.0881
- **Test R²**: 0.415
The R² value of 0.415 suggests that while nearly half of the divergence is a "predictable" transformation of the base model's state, a significant portion (58.5%) remains unexplained, representing "surprising" shifts.

### Visualizations
- **KL Scatter Plot**: [results/kl_scatter_by_ds.png] shows that GSM8K has much higher variance in KL divergence compared to Alpaca.
- **Surprise by Dataset**: [results/residual_by_ds.png] confirms that GSM8K tokens are, on average, much more "surprising" (higher residuals) than Alpaca tokens.

### Top Surprising Tokens (Overall)
| Rank | Token | Dataset | True KL | Pred KL | Residual |
|------|-------|---------|---------|---------|----------|
| 1 | 'Ġglasses' | gsm8k | 3.5801 | 0.5264 | 3.0537 |
| 2 | 'Ġstarts' | gsm8k | 3.0254 | 0.1907 | 2.8347 |
| 3 | 'Ġdownload'| gsm8k | 2.8242 | -0.0013 | 2.8256 |
| 4 | 'Ġbefore' | gsm8k | 3.3398 | 0.5546 | 2.7853 |
| 5 | 'Ġbut' | gsm8k | 2.2754 | -0.0010 | 2.2764 |

## 5. Analysis & Discussion
- **Reasoning vs. Style**: The divergence in GSM8K is significantly more "surprising" than in Alpaca. This supports the idea that instruction tuning affects reasoning tasks more fundamentally than simple stylistic tasks.
- **Specific Content Surprises**: Tokens like 'glasses', 'starts', and 'download' in GSM8K are part of problem descriptions. The high residual suggests the Instruct model pays "unexpected" attention or applies an unexpected shift in probability to these entities compared to the base model.
- **Negative Surprises**: Some tokens (like 'Ġthat' in Alpaca) had a high Predicted KL but low True KL. This means the model's state suggested a style shift was imminent, but the Instruct model followed the base distribution more closely than expected.
- **Structural Shifts**: Numerical tokens and sentence structure markers ('.', 'ĊĊ') are often surprising, indicating that the exact placement of newlines and periods in structured responses is a highly non-linear effect of alignment.

## 6. Limitations
- **Sample Size**: Only 30 samples total were used. A larger dataset might reveal more robust patterns.
- **Single Layer**: We only used hidden states from layer 14. Different layers might provide better or different predictability.
- **Model Size**: 1.5B models might behave differently from 70B+ models where alignment might be more subtle or more drastic.

## 7. Conclusions & Next Steps
- **Conclusion**: Instruct models diverge from base models in a way that is only partially predictable from the base model's internal state. Reasoning-heavy tasks contain the most "surprising" divergences, particularly at tokens that define problem constraints or structure transitions.
- **Next Steps**:
  - Scale the analysis to larger models (e.g., Qwen-72B or Llama-3-70B).
  - Use multiple layers or an ensemble of layers for the predictor.
  - Test if "surprising" tokens correlate with areas where the model is more likely to hallucinate or fail.
