#include "tinygpt.h"
#include <ctype.h>
#include <stddef.h>
#include <string.h>

const char *const vocabulary[VOCAB_SIZE] = {
    "<unk>", "<bos>", "<eos>", ".", "the", "dragon",
    "robot", "cat", "went", "to", "cave", "lab",
    "garden", "found", "a", "key", "bolt", "fish"
};

int word_id(const char *word) {
    for (int i=0; i<VOCAB_SIZE; i++) {
        if (strcmp(word, vocabulary[i]) == 0) return i;
    }
    return 0; /* <unk> */
}

/* Lowercase ASCII words, treat '.' as a token, ignore other punctuation.
   This is a TOY tokenizer: it does not perform real GPT subword tokenization. */
int tokenize(const char *text, int ids[CONTEXT]) {
    int count = 1;
    ids[0] = word_id("<bos>");
    char word[64];
    int size = 0;
    for (size_t i = 0;; i++) {
        unsigned char ch = (unsigned char)text[i];
        if (isalnum(ch) || ch == '_') {
            if (size < (int)sizeof(word)-1) {
                word[size++] = (char)tolower(ch);
            }
        } else {
            if (size > 0) {
                if (count >= CONTEXT) return -1;
                word[size] = '\0';
                ids[count++] = word_id(word);
                size = 0;
            }
            if (ch == '.') {
                if (count >= CONTEXT) return -1;
                ids[count++] = word_id(".");
            }
            if (ch == '\0') break;
        }
    }
    return count;
}
