# Required Experiment Worksheet

**Team:** 13 - Haoqing Wang, Yilin Yao, Haoran Yu, Yanzhe Wang, Xiantu Zhu

**Date:** 6 December 2026  
**Git commit / version:** `ed582d8` (from `git rev-parse --short HEAD`)

Run the commands from `student/`. Complete this worksheet as a team and submit it in your [`TinyGPT` release](Student_Assignment.md#required-release) **before the Project Expo**. The instructor reviews it at the Expo as part of your Expo score.

## 1. Why context matters

Run `./tinygpt --compare "PROMPT"` for each prompt and record both models' top predictions.

| Prompt | Bigram top token | Transformer top token |
|---|---|---|
| the dragon went to the | dragon (22.222%, tied) | cave (99.999%) |
| the robot went to the | dragon (22.222%, tied) | lab (100.000%) |
| the cat went to the | dragon (22.222%, tied) | garden (99.999%) |

What word did you change? Explain why the bigram sees the same final token in both prompts and how the Transformer can use the word you changed.

**Answer:** We changed the subject from `dragon` to `robot`, then to `cat`. All three prompts end in `the`, so the bigram model returns the same distribution. The Transformer can attend to the earlier subject. Its top prediction changed from `cave` to `lab` to `garden`.

**Hypothesis before running:** We expected these three destinations and an identical bigram distribution. **Independent variable:** the subject noun. **Controlled variables:** all other words, their positions, and the final token. **Conclusion:** hypothesis supported.

~~~sh
./tinygpt --compare "the dragon went to the"
./tinygpt --compare "the robot went to the"
./tinygpt --compare "the cat went to the"
~~~

| Subject | Model | Rank 1 | Rank 2 | Rank 3 |
|---|---|---|---|---|
| Dragon | Bigram | dragon (22.222%) | robot (22.222%) | cat (22.222%) |
| Dragon | Transformer | cave (99.999%) | garden (0.001%) | `.` (0.000%) |
| Robot | Bigram | dragon (22.222%) | robot (22.222%) | cat (22.222%) |
| Robot | Transformer | lab (100.000%) | garden (0.000%) | bolt (0.000%) |
| Cat | Bigram | dragon (22.222%) | robot (22.222%) | cat (22.222%) |
| Cat | Transformer | garden (99.999%) | cave (0.001%) | lab (0.000%) |


## 2. Check the causal mask

Run `./tinygpt --inspect "the dragon went to the"`. Find the row for `dragon`. Which tokens can it attend to? Which tokens are future tokens for this row?

**Answer:** At position 2, `dragon` can attend to `<bos>`, the first `the`, and itself. The future tokens are `went`, `to`, and the final `the` (positions 3-5).

| Query / key | 0: BOS | 1: the | 2: dragon | 3: went | 4: to | 5: the | Displayed sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0: BOS | 100.0% | -- | -- | -- | -- | -- | 100.0% |
| 1: the | 32.9% | 67.1% | -- | -- | -- | -- | 100.0% |
| 2: dragon | 42.1% | 36.0% | 21.9% | -- | -- | -- | 100.0% |
| 3: went | 24.3% | 24.2% | 26.8% | 24.7% | -- | -- | 100.0% |
| 4: to | 47.5% | 6.7% | 9.4% | 7.1% | 29.2% | -- | 99.9% |
| 5: the | 13.0% | 17.5% | 38.5% | 23.5% | 1.9% | 5.7% | 100.1% |

The final query gives its largest weight (38.5%) to the value vector at position 2, `dragon`. The probability of `cave` also depends on the values, projections, residual connections and feed-forward layer. Rounding explains why two displayed row totals differ from 100%.


Run `make test` and record the result of `causal mask has no future attention` and `attention weights sum to one per row`. The inspector shows `--` at future positions. The tests check the actual numerical weights.

**Test results:**

~~~text
PASS causal mask has no future attention
PASS attention weights sum to one per row
PASS future words do not change earlier representations
~~~

**Prefix invariance.** We compared the shared positions 0-3 using:

~~~sh
./tinygpt --inspect "the dragon went"
./tinygpt --inspect "the dragon went to the"
~~~

| Entry (query, key) | Short prompt | Extended prompt |
|---|---:|---:|
| (2, 1) dragon to first the | 36.0% | 36.0% |
| (3, 2) went to dragon | 26.8% | 26.8% |

All shared-prefix weights matched to one decimal place. The printer displays `--` whenever the key position exceeds the query position, regardless of the stored value. The tests checked the numerical weights and verified that appending tokens left earlier representations unchanged. The individual JOJ test for `self_attention()` passed on 6 December 2026.

Why would giving a future token a score of zero and including it in softmax still give that token some attention?

**Answer:** A score of zero contributes exp(0) = 1 to the softmax numerator and therefore receives positive weight. We normalize only the scores for positions 0 through the current query position; future positions remain at zero weight.

## 3. Find a model limitation

Choose a prompt outside the training examples or one with an unknown word. Run `./tinygpt --compare "PROMPT"` and record the Transformer's top prediction. What did this result teach you about when the model is useful or unreliable?

**Prompt:** `the spaceship went to the`

~~~sh
./tinygpt --compare "the spaceship went to the"
~~~

**Observed prediction:** The Transformer's top token for this prompt was not recorded in the team worksheet.

**Explanation:** The tokenizer maps `spaceship` to `<unk>` (ID 0). All unknown subject words therefore supply the same token ID in this position. The model can use the rest of the prompt, but it cannot distinguish different unknown subjects from their spelling.

### Boundary checks

The behavior below follows the supplied tokenizer and CLI source. The local tests passed the unknown-token and context-overflow checks.

~~~sh
./tinygpt --inspect "the spaceship went to the"
./tinygpt --predict "the dragon went to the cave found a"
./tinygpt --predict "the dragon went to the cave ."
~~~

| Test | Result | Explanation from source |
|---|---|---|
| Unknown token | The prompt fits; `spaceship` becomes `<unk>`. | `word_id()` returns 0 for an unknown word. The inspector displays the vocabulary label for its ID. |
| Overlength input | Rejected with “Input too long: up to 7 user tokens allowed.” | The leading `<bos>` uses one slot. The eighth user token makes `tokenize()` return -1; the CLI exits with status 2. |
| Context boundary | Seven user tokens plus `<bos>` fill all eight positions. | The period counts as a token. `run_predict()` accepts this length and prints three predictions. |

### Greedy generation

~~~sh
./tinygpt --generate "the robot went to the"
~~~

**Continuation:** The recorded top prediction establishes the first eligible token, `lab`. The full generation output was not recorded.

**Stopping condition:** The prompt occupies six positions including `<bos>`, leaving room for at most two more tokens. Generation stops at eight positions or earlier if it selects `<eos>`. The exact stopping event for this run was not recorded.

**Overall findings:** Changing the subject changed the top prediction to `cave`, `lab`, or `garden`. Appending “to the” left the attention weight from `went` to `dragon` at 26.8%, consistent with causal masking. These prompts come from the training stories and do not establish generalization. Predictions are constrained by the 18-token vocabulary and eight-position context.

## Appendix A. Model and implementation overview

**Project:** TinyGPT - A one-block causal Transformer.  
**Objective:** Investigate how the Transformer uses context to predict the next token, compare it with a bigram baseline, and evaluate the implementation through controlled experiments.

**Build:** Successful using the supplied Makefile in `student/`. Executable: `./tinygpt`.

~~~sh
make
./tinygpt --help
~~~

| Configuration | Value |
|---|---|
| Vocabulary | 18 tokens |
| Context capacity | 8 positions, including `<bos>` |
| Model dimension | 8 features |
| FFN hidden dimension | 16 features |

| Stage | Function(s) | Team member(s) listed in worksheet | Output |
|---|---|---|---|
| Tokenization | `tokenize()` | Xiantu Zhu | Token IDs beginning with `<bos>`, and the sequence length. |
| Embedding | `make_embeddings()` | Xiantu Zhu | One eight-dimensional vector per token combining token and position embeddings. |
| Causal self-attention | `self_attention()` | Yanzhe Wang | One updated eight-dimensional vector per token and an attention matrix with zero weight on future positions. |
| Feed-forward network | `feed_forward()` | Haoqing Wang | One eight-dimensional vector per token after two linear layers, ReLU and residual addition. |
| Output projection and softmax | `predict_next()`, `softmax()` | Haoqing Wang and Xiantu Zhu | A probability distribution over all 18 possible next tokens, computed from the final position. |

**Parameters and decoding:** `weights.h` supplies trained parameters, which stay fixed during inference. At each generation step the program selects the highest-probability eligible token, excluding `<bos>` and `<unk>`.

## Appendix B. Change and debugging log

| Field | Entry 1 | Entry 2 |
|---|---|---|
| Date | 4 December 2026 | 5 December 2026 |
| Function or file | `softmax()` | Repository-wide JOJ health check |
| Issue observed | Code review found that softmax could write past its temporary array. | JOJ stopped during the health check before the attention test ran. |
| Cause and evidence | `initial_prob[8]` has valid indices 0-7. Prediction passes 18 scores, so index 8 is the first out-of-bounds write. | The report flagged non-ASCII characters in `tinygpt.cpp` and a commit author email absent from the course roster. |
| Change made | Removed the fixed array and used `probabilities` to store and normalize the exponential values. | Replaced Chinese comments and punctuation with ASCII text and configured the repository to use the registered email for the new commit. |
| Verification and result | Local tests passed for stable softmax, normalized output probabilities and all six target predictions. The individual JOJ softmax test also passed. | After the new commit was pushed, JOJ passed the health check and the `self_attention()` test. |
| Status | Verified | Verified |
