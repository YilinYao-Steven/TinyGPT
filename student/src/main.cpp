#include "tinygpt.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef DATA_FILE
#define DATA_FILE "data/stories.txt"
#endif

static int top_index(const float p[], const int excluded[VOCAB_SIZE]) {
    int best=-1;
    for (int i=0; i<VOCAB_SIZE; i++) {
        if (!excluded[i] && (best<0 || p[i]>p[best])) best=i;
    }
    return best;
}

static void show_top(const float p[], int n) {
    int excluded[VOCAB_SIZE]={0};
    for (int i=0; i<n; i++) {
        int best=top_index(p,excluded);
        if (best<0) return;
        printf("  %-9s  %7.3f%%\n",vocabulary[best],100.0*p[best]);
        excluded[best]=1;
    }
}

static void show_attention(const int ids[], int len, const ModelOutput *out) {
    printf("\nAttention matrix (row = query; column = key; future = --):\n");
    printf("%-11s", "query\\key");
    for (int j=0;j<len;j++) printf(" %9s",vocabulary[ids[j]]);
    putchar('\n');
    for (int i=0;i<len;i++) {
        printf("%-11s",vocabulary[ids[i]]);
        for (int j=0;j<len;j++) {
            if (j>i) printf(" %9s","--");
            else printf(" %8.1f%%",100.0f*out->attention[i][j]);
        }
        putchar('\n');
    }
    printf("Rows should sum to 100%%. Attention is not a complete explanation of a prediction.\n");
}

static void run_predict(const char *prompt, int inspect) {
    int ids[CONTEXT];
    int len=tokenize(prompt,ids);
    if (len<0) {
        fprintf(stderr,"Input too long: up to %d user tokens allowed.\n",CONTEXT-1);
        exit(2);
    }
    ModelOutput out;
    predict_next(ids,len,&out);
    printf("Prompt: %s\n",prompt);
    printf("Top 3 next-token predictions:\n");
    show_top(out.probabilities,3);
    if (inspect) show_attention(ids,len,&out);
}

static void run_compare(const char *prompt) {
    int ids[CONTEXT];
    int len=tokenize(prompt,ids);
    if (len<0) { fprintf(stderr,"Prompt too long.\n"); exit(2); }
    static int counts[VOCAB_SIZE][VOCAB_SIZE];
    if (!bigram_train_file(DATA_FILE,counts)) {
        fprintf(stderr,"Cannot load %s. Run from project directory.\n",DATA_FILE);
        exit(2);
    }
    float bigram[VOCAB_SIZE];
    bigram_predict(ids[len-1],(const int (*)[VOCAB_SIZE])counts,bigram);
    ModelOutput out;
    predict_next(ids,len,&out);
    printf("Prompt: %s\nBigram (only the last token):\n",prompt);
    show_top(bigram,3);
    printf("Transformer (whole context):\n");
    show_top(out.probabilities,3);
}

static void run_generate(const char *prompt) {
    int ids[CONTEXT];
    int len=tokenize(prompt,ids);
    if (len<0) { fprintf(stderr,"Prompt too long.\n"); exit(2); }
    printf("Starting text: %s\nGenerated continuation:",prompt);
    for (int step=0; len<CONTEXT; step++) {
        ModelOutput out;
        predict_next(ids,len,&out);
        int excluded[VOCAB_SIZE]={0};
        /* Do not emit a beginning token or unknown token in generation. */
        excluded[word_id("<bos>")]=1;
        excluded[word_id("<unk>")]=1;
        int next=top_index(out.probabilities,excluded);
        if (next==word_id("<eos>") || next<0) break;
        if (next==word_id(".")) printf(".");
        else printf(" %s",vocabulary[next]);
        ids[len++]=next;
    }
    printf("\nNote: greedy generation stops at %d context tokens.\n",CONTEXT);
}

static void usage(const char *program) {
    puts("TinyGPT: a one-block causal Transformer in C++20\n");
    printf("Usage: %s [--help | MODE \"PROMPT\"]\n", program);
    puts("  --help                Show this help.");
    puts("  --predict \"PROMPT\"    Show the top three next-token probabilities.");
    puts("  --inspect \"PROMPT\"    Show predictions and the attention matrix.");
    puts("  --compare \"PROMPT\"    Compare the bigram and Transformer predictions.");
    puts("  --generate \"PROMPT\"   Append the top eligible token repeatedly.");
    puts("  No arguments         Predict interactively. Enter a blank line to exit.");
    printf("\nExample: %s --compare \"the dragon went to the\"\n", program);
    printf("Input limit: %d tokens from your prompt. <bos> takes the first context slot.\n",
           CONTEXT - 1);
}

int main(int argc, char *argv[]) {
    if (argc==1) {
        char buffer[256];
        puts("TinyGPT interactive prediction (blank line to exit).\n");
        while (1) {
            fputs("Your prompt> ",stdout);
            if (!fgets(buffer,sizeof(buffer),stdin) || buffer[0]=='\n') break;
            buffer[strcspn(buffer,"\r\n")]='\0';
            int ids[CONTEXT];
            if (tokenize(buffer,ids)<0) { puts("Too long: 7 words maximum."); continue; }
            run_predict(buffer,0);
            putchar('\n');
        }
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        usage(argv[0]);
        return 0;
    }
    if (argc != 3) {
        usage(argv[0]);
        return 2;
    }
    if      (strcmp(argv[1],"--predict")==0)  run_predict(argv[2],0);
    else if (strcmp(argv[1],"--inspect")==0) run_predict(argv[2],1);
    else if (strcmp(argv[1],"--compare")==0) run_compare(argv[2]);
    else if (strcmp(argv[1],"--generate")==0)run_generate(argv[2]);
    else { usage(argv[0]); return 2; }
    return 0;
}
