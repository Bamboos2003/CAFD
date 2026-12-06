# Metrics and reporting conventions

Evaluation writes per-sample results to `evaluation_results.json` and
benchmark summaries to `accuracy_metrics.json`.

## Quality

`is_correct` scores the option letter parsed from the generated answer. Paper
accuracy uses these predictions and gives each benchmark equal weight when
averaging across benchmarks. Option-logit accuracy is a separate diagnostic.

## Retention

The configured budget applies to audio and video tokens. Text tokens are kept.
`overall_*_token_retention_ratio` divides the total tokens kept by the total
before compression; `avg_sample_*_token_retention_ratio` averages the per-sample
ratios. SEATS reports encoder-stage token counts and configured layer-average
targets separately.

## Analytical prefill compute

`prefill_total_flops` estimates LLM prefill cost with one unit per
multiply-accumulate. `prefill_total_tflops` stores the same count divided by
$10^{12}$. `FLOPs` is a legacy alias for `prefill_total_flops`.

Here $N$ is the layer sequence length, $D$ the hidden dimension,
$D_{\mathrm{kv}}$ the KV projection width, and $I$ the MLP dimension.

$$
\begin{aligned}
C_{\mathrm{layer}}(N) &= 2ND^2 + 2NDD_{\mathrm{kv}} + 2N^2D + 3NDI, \\
C_{\mathrm{head}} &= N_{\mathrm{head}}DV, \\
C_{\mathrm{total}} &= \sum_{\ell=1}^{L} C_{\mathrm{layer}}(N_\ell) + C_{\mathrm{head}}.
\end{aligned}
$$

$L$ is the number of decoder layers, $N_\ell$ the sequence length at layer $\ell$,
$N_{\mathrm{head}}$ the sequence length at the LM head, and $V$ the vocabulary size.
Pre-LLM methods use one sequence length across layers. SEATS uses each layer's
actual sequence length.

## Timing and memory

Timings are wall-clock.

| Field | Measures | Unit |
| --- | --- | --- |
| `e2e_latency_s` | Full per-sample time, including prompt construction and result bookkeeping. | s |
| `inference_e2e_latency_s` | Time from preprocessing through answer parsing. | s |
| `model_generate_latency_s` | Time spent in `model.generate`. | s |
| `peak_mem_allocated_gb` | Peak GPU memory used by tensors during generation. | GiB |
| `peak_mem_reserved_gb` | Peak GPU memory held by the CUDA allocator during generation. | GiB |
