# Student Quick Start: TinyGPT in C++ (2 Weeks)

You are implementing the **forward pass** of a pretrained mini-Transformer; you are **not** expected to train the weights.

## Compile

Use a C++20 compiler and `make`. The starter uses C-style functions, arrays, and loops.

In a terminal, enter this `student/` directory and run:

```sh
make
./tinygpt --predict "the dragon went to the"
./tinygpt --inspect "the cat found a"
./tinygpt --compare "the robot went to the"
./tinygpt --generate "the dragon"
make test
```

**Important:** The starter **compiles**, but its predictions are initially placeholders and its tests will fail. Finish the TODOs in `src/tinygpt.cpp` to get meaningful results.

## Implement these functions in order

1. `dot_product()`
2. `softmax()` (subtract the largest score first)
3. `make_embeddings()`
4. `self_attention()` (Q/K/V, causal masking, output projection and residual)
5. `feed_forward()` (ReLU and residual)
6. `predict_next()` (wire the stages and turn final scores into probabilities)

`src/vocab.cpp`, `src/bigram.cpp`, `src/main.cpp`, `include/tinygpt.h`, and `include/weights.h` are provided. Use the supplied trained arrays for the function checks.

Run `make test` as you finish each function. If any test fails, focus on the earliest failed check. You can also use `./tinygpt --inspect "the dragon went to the"` to examine attention.

The input length is at most seven user tokens, because `<bos>` consumes the eighth slot. Text is lowercased; out-of-vocabulary words map to `<unk>`. The six training stories are deliberately simple: successful predictions mean the model fitted this toy corpus, **not** that it understands the world.

See `../docs/Student_Assignment.md` for the suggested schedule and roles, `../docs/Transformer_Basics.md` for model concepts, and `../docs/Experiment_Worksheet.md` for the experiments.

## Assessment and creativity

Read the [assignment](../docs/Student_Assignment.md) for the release steps and the [rubric](../docs/Rubric.md) for scoring. JOJ is worth 60 points. The Project Expo is worth 40 points and includes the worksheet submitted before the Expo, a 2-minute on-site demo, and a 2-minute Q&A.
