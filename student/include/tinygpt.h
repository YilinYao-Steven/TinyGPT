#ifndef TINYGPT_H
#define TINYGPT_H

/* Project constants - match instructor's trained weights. */
#define VOCAB_SIZE 18
#define CONTEXT 8
#define D_MODEL 8
#define D_FF 16

/* Attention is [query_position][key_position]. */
typedef struct {
    float attention[CONTEXT][CONTEXT];
    float probabilities[VOCAB_SIZE];
} ModelOutput;

extern const char *const vocabulary[VOCAB_SIZE];
int word_id(const char *word);
/* Prefixes token ID <bos>; returns number of IDs, or -1 if too long. */
int tokenize(const char *text, int ids[CONTEXT]);

/* Stable softmax over a floating-point array of length n. */
void softmax(const float scores[], float probabilities[], int n);
/* Returns dot product of vectors a,b of length n. */
float dot_product(const float a[], const float b[], int n);

/* Input IDs include <bos>; output is a vector per position. */
void make_embeddings(const int ids[], int length,
                     float x[CONTEXT][D_MODEL]);
void self_attention(float x[CONTEXT][D_MODEL], int length,
                    float h[CONTEXT][D_MODEL],
                    float weights[CONTEXT][CONTEXT]);
void feed_forward(float h[CONTEXT][D_MODEL], int length,
                  float z[CONTEXT][D_MODEL]);
void predict_next(const int ids[], int length, ModelOutput *result);

/* Simple baseline: transition-count model, not a Transformer. */
int bigram_train_file(const char *filename, int counts[VOCAB_SIZE][VOCAB_SIZE]);
void bigram_predict(int last_id,
                    const int counts[VOCAB_SIZE][VOCAB_SIZE],
                    float probabilities[VOCAB_SIZE]);

#endif
