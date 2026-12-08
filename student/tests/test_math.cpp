#include "tinygpt.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures=0;
static void check(int cond,const char *desc) {
    printf("%s %s\n",cond?"PASS":"FAIL",desc);
    if (!cond) failures++;
}
static int approx(float a,float b,float tol) { return fabsf(a-b)<tol; }
static void test_case(const char *prompt,const char *expected) {
    int ids[CONTEXT];
    int length=tokenize(prompt,ids);
    ModelOutput out;
    predict_next(ids,length,&out);
    int best=0;
    for (int i=1;i<VOCAB_SIZE;i++)
        if (out.probabilities[i]>out.probabilities[best]) best=i;
    char label[140];
    snprintf(label,sizeof(label),"prediction: '%s' => '%s'",prompt,expected);
    check(strcmp(vocabulary[best],expected)==0,label);
}
int main(void) {
    int ids[CONTEXT];
    int length=tokenize("The Dragon went to the",ids);
    check(length==6,"tokenizer includes <bos> and five words");
    check(ids[0]==word_id("<bos>") && ids[2]==word_id("dragon"),"case-insensitive word IDs");
    length=tokenize("a mystery .",ids);
    check(length==4 && ids[2]==word_id("<unk>") && ids[3]==word_id("."),"unknown word and punctuation");
    length=tokenize("the dragon went to the cave . another",ids);
    check(length==-1,"context overflow rejected");
    const float a[3]={1,2,3},b[3]={4,5,6};
    check(approx(dot_product(a,b,3),32.0f,0.001f),"dot product = 32");
    const float scores[3]={1000,1001,999};
    float p[3];
    softmax(scores,p,3);
    check(approx(p[0]+p[1]+p[2],1.0f,1e-4f) && p[1]>p[0] && p[0]>p[2],
          "stable softmax sums to 1 and preserves rank");
    length=tokenize("the dragon went to the",ids);
    ModelOutput out;
    predict_next(ids,length,&out);
    int mask_ok=1, rows_ok=1;
    for (int i=0;i<length;i++) {
        float total=0;
        for (int j=0;j<length;j++) {
            if (j>i && fabsf(out.attention[i][j])>1e-5f) mask_ok=0;
            total+=out.attention[i][j];
        }
        if (!approx(total,1.0f,1e-3f)) rows_ok=0;
    }
    check(mask_ok,"causal mask has no future attention");
    /* Causality property: adding later tokens must not change earlier outputs. */
    int prefix_ids[CONTEXT];
    int prefix_len=tokenize("the dragon",prefix_ids);
    float x_short[CONTEXT][D_MODEL], x_long[CONTEXT][D_MODEL];
    float h_short[CONTEXT][D_MODEL], h_long[CONTEXT][D_MODEL];
    float a_short[CONTEXT][CONTEXT],a_long[CONTEXT][CONTEXT];
    make_embeddings(prefix_ids,prefix_len,x_short);
    make_embeddings(ids,length,x_long);
    self_attention(x_short,prefix_len,h_short,a_short);
    self_attention(x_long,length,h_long,a_long);
    int prefix_same=1;
    for (int t=0;t<prefix_len;t++) for (int d=0;d<D_MODEL;d++) {
        if (!approx(h_short[t][d],h_long[t][d],1e-3f)) prefix_same=0;
    }
    check(prefix_same,"future words do not change earlier representations");
    check(rows_ok,"attention weights sum to one per row");
    float total=0;
    for (int i=0;i<VOCAB_SIZE;i++) total+=out.probabilities[i];
    check(approx(total,1.0f,1e-3f),"output probabilities sum to one");
    test_case("the dragon went to the","cave");
    test_case("the robot went to the","lab");
    test_case("the cat went to the","garden");
    test_case("the dragon found a","key");
    test_case("the robot found a","bolt");
    test_case("the cat found a","fish");
    printf("\n%d failed tests.\n",failures);
    return failures?1:0;
}
