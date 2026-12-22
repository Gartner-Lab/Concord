# Choosing a technical batch

With `domain_key` set and `p_intra_domain=1.0`, the standard sampler draws each minibatch from one group. Two masked views of the same cell form a positive pair. Other cells supply contrasts within the group. This reduces the incentive to separate groups by technical differences. It cannot guarantee alignment, remove every batch effect or distinguish perfectly confounded biology and technology.

## Decision procedure

1. Identify the experimental unit and biological question. Cross-tabulate plausible technical units with known states, tissue, donor, condition and time. Treat missing labels and disjoint populations as uncertainty.
2. If the group reflects technical preparation and contains diverse cells with overlap across groups, consider it for `--batch-key`. A nested field with only one level per batch might be a run ID or another technical field. The inspector reports nesting without deciding what it means.
3. When each library contains one sorted population, a library-only minibatch has no between-population contrasts. Check for a coarser technical run covering multiple populations. Use no domain if the whole experiment shares one run and no appropriate grouping exists.
4. If biology and batch coincide, describe that limitation. A control with no domain and an explicit biological preservation check are more informative than declaring the confounding solved. Do not assume stage, donor, treatment or genotype should be removed.
5. Inspect group sizes. The sampler removes repeated cell indices and discards minibatches with fewer than four distinct cells. Under the default sampling scheme, groups of one to three cells can receive embeddings without contributing any training minibatches. Investigate finer-than-intended IDs. Never relabel unrelated cells just to meet a threshold.

## Worked cases

| Design | Candidate choice and check |
| --- | --- |
| Four sorted populations in separate libraries in each of two runs | Use `run` when the same populations recur in each run. Compare within-population run mixing and population preservation. Do not use the eight library IDs automatically. |
| One library per developmental stage | Stage and technical effects are inseparable from the design alone. Compare a pooled fit with the library-aware fit. Examine known shared cell states and transitions. |
| Donors multiplexed in a capture | Consider the capture if there are multiple captures. Donor may be a biological replicate. Preserve it for downstream analysis. |
| Different populations or treatments with no technical replication | Report non-identifiability. Compare with a pooled baseline and seek external controls. More mixing is not a validation criterion on its own. |
| Many studies with repeated samples | Check whether sample IDs repeat across studies. Define globally unique technical units only when the study design supports that choice. |
| One general-purpose PBMC sample | Omit both group arguments. Evaluate cell neighborhoods and marker coherence. There is no between-sample mixing test. |

## Two different batch parameters

- `--feature-batch-key` maps to `select_features(batch_key=...)`. A failed within-batch variance fit can fall back to pooled ranking. Read `prepare.selection.pooled_retry` and `prepare.selection.warnings`. To isolate the effect of training domains, reuse one prepared matrix for both fits.
- `--batch-key` maps to `Concord(domain_key=...)`. `--p-intra-domain` changes the requested fraction of **cells** drawn from the anchor group in a minibatch with global sampling. It does not specify the fraction of minibatches. Reducing it can expose technical contrasts. CONCORD warns below 0.95 with positive `clr_beta`. Treat this as a sensitivity experiment, not a cure for confounding.

## Interpret the checks

For a group with `n` cells among `N` evaluated cells, a focal cell's random same-group baseline is `(n - 1) / (N - 1)`. The report averages over cells. The conditional score restricts each cell's existing nearest neighbors to those sharing the given label, excludes cells with none and averages the corresponding within-label baselines. Check `cells_with_neighbors`. A label seen in only one batch gives a trivial conditional baseline of one. For more than 60 labels the report keeps only the aggregate.

Compare each candidate against a control with `--check-key` and no `--batch-key`. High same-batch fractions can reflect composition or technical separation. Low fractions can reflect loss of biological distinctions. Check several seeds on the same cells. The uniform-logit loss reference depends on actual minibatch size and objective. A loss near a theoretical value cannot diagnose a particular biological confound.
