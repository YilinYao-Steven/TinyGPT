# TinyGPT project

## The noticeboard that lost its endings

One rainy morning, the town's automatic noticeboard stopped printing the last word of each announcement. Two messages appeared as `the dragon went to the ___` and `the robot went to the ___`. The old word predictor saw only `the` and suggested the same destination for both. The dragon was headed for the cave, the robot for the lab, and the cat was still waiting for directions to the garden. Can you build a predictor that remembers who's going where?

## What is a bigram?

A **bigram** is a pair of neighboring tokens, such as `a key`. The bigram predictor counts these pairs in the training stories and uses the counts to guess what follows the final token. In the supplied stories, `a` is followed once each by `key`, `bolt`, and `fish`. For any prompt ending in `a`, each of those three words gets a probability of one third.

## What is a Transformer?

A **Transformer** is a type of neural network that uses **attention** to combine information from different positions in a sequence. TinyGPT can use the earlier words in the prompt when predicting what comes next.

The paper that introduced the Transformer is titled [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762).

You'll complete TinyGPT's forward pass using supplied trained weights. Read [Transformer Basics](Transformer_Basics.md) to see how the model turns words into numbers, combines information from earlier tokens, and predicts the next token.

Work in teams of 4–5 students and schedule your own work outside class over two weeks. The tokenizer and command-line interface are provided. Plain arrays, functions, and loops in C++20 are enough.

## Start here

From the student pack's top directory, run:

```sh
cd student
make
./tinygpt --help
./tinygpt --compare "the dragon went to the"
```

`--help` lists the available modes. `--compare` runs the bigram and the Transformer on the quoted prompt. The Transformer starts with placeholder outputs. As you finish the TODOs, use `make test` to track progress. For examples of every mode, see [Command-line modes](Setup_and_Troubleshooting.md#command-line-modes).

## What you need to do

Complete these six functions in [tinygpt.cpp](../student/src/tinygpt.cpp). Use the supplied weights, vocabulary, and stories for the core checks.

| Function | What to implement |
| --- | --- |
| `dot_product()` | Sum the elementwise products. |
| `softmax()` | Subtract the largest score before exponentiating, then normalize. |
| `make_embeddings()` | Add the token and position vectors. |
| `self_attention()` | Compute Q/K/V and scaled scores. For position `t`, normalize only keys `0..t`, combine their values, then add the projected result to the input. |
| `feed_forward()` | Apply the two layers with ReLU between them and add the input as a residual. |
| `predict_next()` | Use the last position to produce 18 scores and fill `ModelOutput` with probabilities and attention weights. |

Run `make test` as you finish each function. It checks [six target predictions from the training stories](../student/data/expected_predictions.csv). Complete the [required experiment worksheet](Experiment_Worksheet.md) as a team. For code patterns, see the [loop cheat sheet](C_Loop_Cheat_Sheet.md).

## How to submit

### Push a function to run JOJ tests

Use the exact scope below for the function you want to test. Put it inside parentheses in the commit message and add `[build joj]` at the end to request compilation and correctness tests.

| Function | Commit scope |
| --- | --- |
| `dot_product()` | `dot` |
| `softmax()` | `softmax` |
| `make_embeddings()` | `embedding` |
| `self_attention()` | `attention` |
| `feed_forward()` | `forward` |
| `predict_next()` | `predict` |

For example, after staging your changes to `dot_product()`:

```sh
git commit -m "feat(dot): implement dot product [build joj]"
git push
```

### Required release

Publish your team’s Gitea release **before the Project Expo**.

1. Commit and push your implementation and the completed [experiment worksheet](Experiment_Worksheet.md). In the last commit you push before this release, use `TinyGPT` as the scope and add `[build joj]` at the end. For example, `feat(TinyGPT): submit required project [build joj]`.
2. In Gitea, open **Releases → New Release**. Set both **Tag Name** and **Release Title** to `TinyGPT`, with the tag pointing to that commit. Click **Publish Release** to trigger final JOJ grading for the six functions. The instructor checks your submitted worksheet at the Expo as part of the Expo score.

## Suggested two-week plan

| Target day | Checkpoint |
| ---------: | ---------- |
| 2 | Build, trace token IDs, run the bigram, and test one input edge case. |
| 4 | Finish the math helpers and embeddings. |
| 6 | Finish causal attention and verify the mask. |
| 8 | Finish the forward pass and verify all six predictions. |
| 9 | Run the tests and submit the code and completed worksheet in the `TinyGPT` release before the Expo. |
| 10 | Show the program and answer questions at the Project Expo. |

Suggested roles are data and baseline, math and embeddings, attention, feed-forward and prediction, and integration and testing. In a team of four, one member can combine data and baseline with integration and testing. Review each other's changes and integrate early.

## Project Expo and scoring

At the Project Expo, give a **2-minute live, on-site demo**, followed by a **2-minute Q&A**. **Slides are not required.** Show a next-token prediction and the attention inspector. Be ready to explain your results and answer questions about your implementation or worksheet.

The project is worth **100 points**. JOJ grades the six functions for **60 points**. The instructor awards **40 points** at the Expo based on the submitted worksheet, live demo, and Q&A. See the [rubric](Rubric.md) for the criteria.

### Important Note on Final Scoring

The final grade will be adjusted based on peer evaluation within your team and instructor evaluation. Each team member will confidentially evaluate their teammates' contributions. Students who receive consistently low peer evaluation scores may have their individual grades reduced, reflecting their actual level of contribution to the group project.
