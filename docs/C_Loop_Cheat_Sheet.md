# C Loop Cheat Sheet for TinyGPT

The model consists mostly of plain C-style loops over small arrays. You do not need pointers to dynamic memory or third-party libraries.

## Add two vectors

```c
float a[3] = {1.0f, 2.0f, 3.0f};
float b[3] = {2.0f, 0.0f, 4.0f};
float sum[3];
for (int i = 0; i < 3; i++) {
    sum[i] = a[i] + b[i];
}
/* sum is {3,2,7} */
```

## Multiply a vector by a matrix

The trained matrices store a weight for each `[input_dimension][output_dimension]` pair:

```c
#define IN 3
#define OUT 2
float input[IN] = {1.0f, 2.0f, 3.0f};
float weight[IN][OUT] = {{1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f}};
float output[OUT] = {0.0f};
for (int j = 0; j < OUT; j++) {
    for (int i = 0; i < IN; i++) {
        output[j] += input[i] * weight[i][j];
    }
}
/* output is {4,5} */
```

The same pattern is used for Q, K, V, and output projections. In TinyGPT's first projections, `IN = OUT = 8`. The feed-forward first layer uses `IN=8, OUT=16`.

## Dot products

The dot product of `{1,2,3}` and `{4,5,6}` is `1*4+2*5+3*6=32`. Write a `for` loop that adds one product per iteration. The `test_math` program checks this result.

## ReLU

```c
float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}
```

## `float`, `expf`, and `sqrtf`

Use `float` consistently for all model arrays. Include `<math.h>` for `expf` and `sqrtf`, and compile with `-lm`. Stable softmax subtracts the largest value from every score before exponentiating.

## Avoid uninitialized memory

Uninitialized local arrays can contain indeterminate values. Use `float a[8] = {0};`, or explicitly set all entries before accumulating values. The attention matrix must have zeros in every forbidden future column.

## Debugging order

Test one function at a time: dot product -> softmax -> embeddings -> attention -> feed-forward -> final projection. Matrix dimension bugs are easier to diagnose before the entire model is assembled.
