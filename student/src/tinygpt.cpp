#include "tinygpt.h"
#include "weights.h"
#include <math.h>
#include <string.h>

// Dot product of two n-length vectors.
float dot_product(const float a[], const float b[], int n) {
    float sum = 0.0f;

   // Multiply matching elements and add the products.
   for (int i = 0; i < n; i++)
   {
      sum += a[i] * b[i];
   }
      return sum;
}

// Numerically stable softmax over n scores.
void softmax(const float scores[], float probabilities[], int n) {
    if (n <= 0) return;
    float max_score = scores[0];

    // Find the highest score.
    for (int i = 1; i < n; i++) {
        if (scores[i] > max_score) {
            max_score = scores[i];
        }
    }

    // Subtract the max before expf to avoid overflow, then accumulate.
    float sum_prob = 0.0f;
    for (int j = 0; j < n; j++) {
        probabilities[j] = expf(scores[j] - max_score);
        sum_prob += probabilities[j];
    }

    // Normalize so the probabilities sum to 1.
    for (int k = 0; k < n; k++) {
        probabilities[k] /= sum_prob;
    }
}

// x[t] = token embedding + position embedding.
void make_embeddings(const int ids[], int length,
                     float x[CONTEXT][D_MODEL]) {
   for(int i=0;i<length;i++)
   {
      for(int j=0;j<8;j++)
      {
         x[i][j]=weight_token_embeddings[ids[i]][j]+weight_position_embeddings[i][j];
      }
   }
}

// Causal self-attention. out[j] += in[i] * weight[i][j] throughout.
void self_attention(float x[CONTEXT][D_MODEL], int length,
                    float h[CONTEXT][D_MODEL],
                    float weights[CONTEXT][CONTEXT]) {
    // Project x into queries, keys and values.
    float q[CONTEXT][D_MODEL], k[CONTEXT][D_MODEL], v[CONTEXT][D_MODEL];
    for (int t = 0; t < length; t++) {
        for (int j = 0; j < D_MODEL; j++) {
            q[t][j] = 0.0f;
            k[t][j] = 0.0f;
            v[t][j] = 0.0f;
            for (int i = 0; i < D_MODEL; i++) {
                q[t][j] += x[t][i] * weight_wq[i][j];
                k[t][j] += x[t][i] * weight_wk[i][j];
                v[t][j] += x[t][i] * weight_wv[i][j];
            }
        }
    }

    memset(h,0,sizeof(float)*CONTEXT*D_MODEL);
    memset(weights,0,sizeof(float)*CONTEXT*CONTEXT);

    // Scaled scores, softmax restricted to j <= t (the causal mask).
    // A single scores row is enough: each row is consumed before the next one.
    for (int t = 0; t < length; t++) {
        float scores[CONTEXT];
        for (int j = 0; j <= t; j++) {
            scores[j] = dot_product(q[t], k[j], D_MODEL) / sqrtf((float)D_MODEL);
        }
        softmax(scores, weights[t], t + 1);
    }

    // Weighted sum of the visible values, project with wo, add residual x[t].
    for (int t = 0; t < length; t++) {
        float context[D_MODEL] = {0.0f};
        for (int j = 0; j <= t; j++) {
            for (int d = 0; d < D_MODEL; d++) {
                context[d] += weights[t][j] * v[j][d];
            }
        }
        for (int d = 0; d < D_MODEL; d++) {
            float projected = 0.0f;
            for (int i = 0; i < D_MODEL; i++) {
                projected += context[i] * weight_wo[i][d];
            }
            h[t][d] = x[t][d] + projected;
        }
    }
}

// Position-wise MLP: 8 -> 16 with ReLU -> 8, plus residual.
void feed_forward(float h[CONTEXT][D_MODEL] , int length , float z[CONTEXT][D_MODEL])
// h and z are 8-by-8 arrays. h holds the input and z holds the output.
// The weight_w arrays hold weights, and the weight_b arrays hold biases.
{
    memset(z, 0, sizeof(float) * CONTEXT * D_MODEL); // Set every element of z to zero.

    for (int t = 0; t < length; t++)
    {
        float hidden[D_FF] = {0}; // Store the 16 first-layer outputs after ReLU.

        for (int j = 0; j < D_FF; j++) // Compute the 16 first-layer outputs.
        {
            float value = weight_b1[j]; // Start the sum with the bias for output j.

            for (int i = 0; i < D_MODEL; i++)
            {
                value += h[t][i] * weight_w1[i][j]; // After this loop, value holds output j at position t before ReLU.
            }

            if (value < 0.0f)
            {
                value = 0.0f; // ReLU sets negative values to zero. 0.0f is a float.
            }

            hidden[j] = value; // Save the result after ReLU for the second layer.
        }

        for (int j = 0; j < D_MODEL; j++) // Compute the 8 second-layer outputs.
        {
            float value = weight_b2[j];

            for (int i = 0; i < D_FF; i++)
            {
                value += hidden[i] * weight_w2[i][j]; // Multiply hidden value i by its second-layer weight and add it to the sum.
            }

            z[t][j] = h[t][j] + value; // Add back the original input and store the result.
        }
    }
}

// Full forward pass. ids must hold 1..CONTEXT valid token IDs.
void predict_next(const int ids[], int length, ModelOutput *result)
{
    memset(result, 0, sizeof(*result));

    float x[CONTEXT][D_MODEL] = {0};
    float h[CONTEXT][D_MODEL] = {0};
    float z[CONTEXT][D_MODEL] = {0};
    float logits[VOCAB_SIZE] = {0};

    make_embeddings(ids, length, x);
    self_attention(x, length, h, result->attention);
    feed_forward(h, length, z);

    // Only the last position feeds the output layer.
    int last = length - 1;

    for (int j = 0; j < VOCAB_SIZE; j++)
    {
        float value = weight_bout[j];

        for (int i = 0; i < D_MODEL; i++)
        {
            value += z[last][i] * weight_wout[i][j];
        }

        logits[j] = value;
    }

    softmax(logits, result->probabilities, VOCAB_SIZE);
}
