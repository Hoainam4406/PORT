# Mathematical specification and audit protocol

## Click generation

For each keyword and observed date, the generator samples 1,200 users without replacement from 10,000 synthetic profiles and samples a product per user from listings observed through that date. Persona ID is user ID modulo five. For a decision on date $t$, the prompt uses the latest snapshot dated strictly before $t$, plus price and sales cues computed from earlier history. A product without an earlier observation receives a fallback dated $t-1$, with its original price and zero discount, sales, reviews, and rating.

The deterministic match rule uses the persona and the values represented in the prompt:

| Persona | Match rule |
|---|---|
| Deal Hunter | A deep-discount cue with discount at least 40%, or a discount of at least 60% |
| Viral Trend Chaser | A hot-selling cue, triggered by at least 30 additional sales between consecutive eligible snapshots |
| Quality Seeker | Rating at least 4.9 and at least 600 reviews |
| Frugal Pragmatist | Price at most 45,000 VND, or at most 65,000 VND with discount at least 40% |
| Casual Browser | Rating at least 4.9 and discount at least 45% |

The deep-discount cue requires a decrease from the preceding price and a current price at the observed historical minimum. The flash-sale cue uses a normalized discount of at least 0.30.

Let $m$ be the largest CLICK token logit minus the largest PASS token logit. Let $b$ be the median margin on the three neutral prompts and $\sigma$ be the sigmoid function. The language model computes

$$
q=\sigma(\operatorname{clip}((m-b)/0.75,-30,30)).
$$

The match rule selects $(l,h)=(0.60,0.85)$ for a match and $(0.01,0.03)$ otherwise. The generator computes $p_\mathrm{click}=\operatorname{round}(l+(h-l)q,4)$, subject to the selected bounds, and draws $y_\mathrm{click}=\mathbb{1}[U<p_\mathrm{click}]$ for a uniform random draw $U$. The probability bands provide substantial ranking signal by construction. The archived labels represent the specified simulator.

## Preprocessing and splits

Stages S1–S3 convert product IDs to integers, parse and order snapshots, fill missing values according to the source, and check that each dynamic record has a static product record. The pipeline builds a keyword-date index using only snapshots strictly earlier than the decision date and joins it to the archived interactions. The label audit checks the reconstructed matching flags, configured probability bands, and temporal cutoff.

Stages S4–S7 split sorted unique interaction product IDs after a seed-42 shuffle. The first floor of 70% is used for training, the next floor of 10% for validation, and the remainder for test. This yields 2,135, 305, and 611 products. All positive training examples and approximately one-quarter of negative training examples are retained. Validation and test keep their original class frequencies. The text embeddings are joined by product ID. Category centroids and persona profiles used by tabular text-similarity features are built from training inputs.

For an eligible history, write $P,P_0,P_{\min},P_{\max},\bar P$ for current, original, minimum, maximum, and mean price. Let $D$ be discount in percentage points, $S,S_0$ be current and first sales count, $\Delta S$ be the sales change used by S2, $R$ be rating, $C$ be review count, and $n$ be snapshot count. The 12 model inputs, in order, are:

| Feature | S4 computation |
|---|---|
| Price ratio | $\operatorname{clip}(P/\max(1000,P_0),0.1,2)$ |
| Discount | $\operatorname{clip}(D/100,0,1)$ |
| Log sales | $\operatorname{clip}(\log(1+\max(0,S))/10,0,1.5)$ |
| Rating | $\operatorname{clip}(R/5,0,1)$ |
| Log reviews | $\operatorname{clip}(\log(1+\max(0,C))/8,0,1.5)$ |
| Minimum price | $\mathbb{1}[P\le P_{\min}+10^{-5}]$ |
| Log sales change | $\operatorname{clip}(\log(1+\max(0,\Delta S))/5,0,1.5)$ |
| Volatility | $(P_{\max}-P_{\min})/\max(1000,P_{\min})$ |
| Price drift | $P/\max(1000,\bar P)$ |
| Sales growth | $\operatorname{clip}((S-S_0)/\max(1,S_0),-1,5)$ |
| Snapshot count | $\min(n,10)/10$ |
| Review presence | $\mathbb{1}[C>0]$ |

The product branch also uses normalized original price $\log(1+\max(0,P_0))/15$ and the current-to-original price ratio. The latter is time-varying and remains available when the dynamic branch is removed.

## PORT architecture and controls

The persona branch concatenates a 32-dimensional persona embedding from a five-entry table with a 32-dimensional linear projection of the four-way product-category one-hot vector. The product branch concatenates a 16-dimensional category embedding, a 64-dimensional text projection, and two independent 16-dimensional price projections. The text projection uses layer normalization, ReLU, and dropout with probability 0.1. The dynamic branch maps its 12 inputs to 64 dimensions using a linear layer, layer normalization, and ReLU.

With branch outputs $h_p,h_s,h_d$ of widths 64, 112, and 64, PORT forms

$$
z=[h_p;h_s;h_d;h_p\odot h_d]\in\mathbb{R}^{304}.
$$

The prediction head has widths $304\to64\to32\to1$. The first hidden layer uses batch normalization, ReLU, and dropout with probability 0.2. The second uses ReLU. The output is one logit. Branch-removal controls zero the designated encoded vector before fusion, which also zeros its Hadamard product. The static-only control zeros both the persona and dynamic vectors, leaving the product branch defined above.

For PORT-placebo, use the full model and the same sampled training rows. Within each group defined by category, decision timestamp, and persona ID, permute the training click labels with the run seed. The operation preserves each group's label count and leaves singleton groups unchanged. The original validation and test labels are used. The control disrupts correspondence between labels and individual examples within strata while retaining the strata's marginal click rates.

## Training and evaluation

E0 uses binary cross-entropy with logits. For label $y$ and model logit $a$, the loss is $\log(1+e^a)-ya$. AdamW uses learning rate $10^{-3}$, weight decay $10^{-4}$, and batch size 256. Validation AUC determines the checkpoint with at most eight epochs and early-stopping patience two. E0 seeds are 42, 123, and 777.

After a sigmoid, the pipeline adjusts the sampled-data probability $v$ for negative retention $r=0.25$ using $v/[v+(1-v)/r+\epsilon]$, where $\epsilon=10^{-12}$. ROC-AUC is the probability that a positive scores above a negative, with half credit for ties. Oracle ROC-AUC uses the archived generating probability instead of a model prediction. It is evaluated on the same labels and specified split, with no oracle input to training. The E0 contrast uses paired bootstrap resampling over test products, with 1,000 replicates on seed-42 predictions. The reported between-run standard deviation is a distinct summary over the three training seeds.

## Data quality and temporal audits

The released audit code reports missing values, duplicate keys, orphan product IDs, time-order violations, embedding coverage, feature ranges, and distribution differences. It also compares observed click frequency with mean generator probability and checks whether sampled-training prevalence is consistent with the probability correction. Feature drift is summarized with the population stability index $\sum_b(p_b-q_b)\log(p_b/q_b)$ using training-derived bins and smoothed frequencies.

The snapshot audit distinguishes change within a product from variation between products. Snapshot counts, gaps, and lag establish how much temporal history was available. The retrospective volatility calculation in the audit is a diagnostic. Model features use the earlier-history index. Short histories and missing ratings require particular care. S1 assigns a normalized rating of 0.90 when reviews are absent, whereas the S4 training inputs use clipped raw rating divided by five. The release preserves that difference to reproduce the reported experiment.

Temporal interventions hold test labels fixed and replace feature values with those from a specified alternative date for the same product. The freshness-only analysis uses a filtered test subset with its own reference. Branch comparisons and diagnostic perturbations measure predictive sensitivity under the specified label generator. Individual feature effects and real-shopper preferences require separate evidence.
