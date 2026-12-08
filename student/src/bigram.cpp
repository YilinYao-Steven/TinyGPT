#include "tinygpt.h"
#include <stdio.h>
#include <string.h>

int bigram_train_file(const char *filename, int counts[VOCAB_SIZE][VOCAB_SIZE]) {
    FILE *fp = fopen(filename, "r");
    if (!fp) return 0;
    memset(counts, 0, sizeof(int) * VOCAB_SIZE * VOCAB_SIZE);
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        int ids[CONTEXT];
        int n = tokenize(line, ids);
        if (n <= 0) { fclose(fp); return 0; }
        for (int i=1; i<n; i++) counts[ids[i-1]][ids[i]]++;
        counts[ids[n-1]][word_id("<eos>")]++;
    }
    fclose(fp);
    return 1;
}

void bigram_predict(int last_id,
                    const int counts[VOCAB_SIZE][VOCAB_SIZE],
                    float probabilities[VOCAB_SIZE]) {
    int total = 0;
    for (int j=0; j<VOCAB_SIZE; j++) total += counts[last_id][j];
    for (int j=0; j<VOCAB_SIZE; j++) {
        /* If no transition was seen, return uniform distribution. */
        probabilities[j] = total ? (float)counts[last_id][j]/total
                                 : 1.0f/VOCAB_SIZE;
    }
}
