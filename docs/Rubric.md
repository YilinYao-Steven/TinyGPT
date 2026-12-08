# TinyGPT grading rubric

**100 points total** across JOJ (60) and the Project Expo (40).

Push with each function's commit scope to get JOJ feedback as you work. Submit the code and [completed worksheet](Experiment_Worksheet.md) in the `TinyGPT` release before the Expo. See the [JOJ push scopes](Student_Assignment.md#push-a-function-to-run-joj-tests) and [release steps](Student_Assignment.md#how-to-submit).

## JOJ (60 points)

Each function earns the points listed if it passes its correctness checks on the code in the `TinyGPT` release. Use `make test` for local feedback while you work. The provided bigram is a baseline for your experiments.

| Function | Correctness checks | Points |
|---|---|---:|
| `dot_product()` | Sums elementwise products for vectors of different lengths and with signed values. | 5 |
| `softmax()` | Matches expected probabilities, including for tied scores and large scores, and sums to one. | 5 |
| `make_embeddings()` | Adds the correct token and position vectors, including when a token appears at two positions. | 10 |
| `self_attention()` | Computes scaled Q/K scores and normalized causal weights, mixes the value vectors, then applies the output projection and residual. | 20 |
| `feed_forward()` | Applies both affine layers, ReLU between them, and the residual connection. | 10 |
| `predict_next()` | Uses the final position for next-token probabilities and returns the attention weights. | 10 |

## Project Expo (40 points)

The instructor reviews each team's submitted worksheet at the Expo and awards one score out of 40 based on the worksheet, the **2-minute on-site demo**, and the **2-minute Q&A**. Slides are not required.

| Evidence | What the instructor checks |
|---|---|
| Worksheet | Records results for the context, causal mask, and model limitation experiments and explains them using the observed results. |
| Live demo | Runs the team's TinyGPT, shows a next-token prediction, and uses the attention inspector. |
| Q&A | Explains the demonstrated behavior and answers questions about the team's implementation or experiments. |

Peer ratings are confidential. Peer and instructor evaluation may adjust individual grades.
