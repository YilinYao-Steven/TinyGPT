# Transformer Basics

TinyGPT's vocabulary contains **18 tokens**. The model gives each entry in that vocabulary a probability of coming next. It reads up to **8 input tokens**, including the start token `<bos>` that the tokenizer adds automatically. That leaves room for **7 tokens from your message**.

The **forward pass** is the sequence of calculations that takes you from the message to those probabilities. The small examples below use made-up numbers. The final walkthrough uses TinyGPT's trained weights.

## 1. Encode the words

A **vector** is an ordered list of numbers. TinyGPT uses vectors so it can multiply, compare, and combine information about words. The tokenizer assigns each **token**, a piece of text such as a word or punctuation mark, a vocabulary ID. For example, the [vocabulary list](../student/data/vocab.txt) gives `cat` ID 7.

At input position $t$, the **token ID** $\mathrm{id}_t$ selects a row from the **token embedding matrix** $E_{\mathrm{token}}$. The position $t$ selects a row from the **position embedding matrix** $E_{\mathrm{pos}}$. Add the two rows entry by entry to get the eight-number **input vector** $x_t$.

$$
x_t = E_{\mathrm{token}}[\mathrm{id}_t] + E_{\mathrm{pos}}[t]
$$

**Small example.** Suppose `cat` is at position 1, its token vector is $[2,1]$, and the position vector is $[0,3]$. Its input vector is $[2+0,\;1+3]=[2,4]$. If `cat` moves, it keeps the same ID and uses a different position vector.

| Where to look | What it contains |
|---|---|
| [vocab.cpp](../student/src/vocab.cpp) | The supplied `tokenize()` splits the text, puts `<bos>` at position 0, and assigns the IDs. |
| [weights.h](../student/include/weights.h) | `weight_token_embeddings` has 18 rows of eight numbers, one per token ID. `weight_position_embeddings` has eight rows of eight numbers, one per position. |
| [tinygpt.cpp](../student/src/tinygpt.cpp) | Complete `make_embeddings()`. For the example above, the code would read rows `weight_token_embeddings[7]` and `weight_position_embeddings[1]`. |

## 2. Calculate query, key, and value

For each position, TinyGPT makes three vectors from the same input vector $x_t$. A **matrix** here is a table of learned numbers. To get one output entry, take one column, multiply its numbers by the matching input entries, and add the products.

$$
q_t=x_tW_Q,\qquad k_t=x_tW_K,\qquad v_t=x_tW_V
$$

**Small example.** Use the input vector $[1,2]$. Three different matrices can keep the input as it is, swap its entries, or double its first entry.

$$
\begin{aligned}
q &= [1,2]\begin{bmatrix}1&0\\0&1\end{bmatrix}=[1,2],\\
k &= [1,2]\begin{bmatrix}0&1\\1&0\end{bmatrix}=[2,1],\\
v &= [1,2]\begin{bmatrix}2&0\\0&1\end{bmatrix}=[2,2].
\end{aligned}
$$

TinyGPT's three matrices are each $8\times8$.

| Vector | What it does | Matrix in [weights.h](../student/include/weights.h) |
|---|---|---|
| **Query vector** $q_t$ | Represents what the position being updated is looking for. | Query weight matrix $W_Q$, stored as `weight_wq` |
| **Key vector** $k_j$ | Gets compared with the query to see how well position $j$ matches. | Key weight matrix $W_K$, stored as `weight_wk` |
| **Value vector** $v_j$ | Supplies the numbers that position $j$ can pass into the result. | Value weight matrix $W_V$, stored as `weight_wv` |

Build all three vectors at the start of `self_attention()`. For a C++ example of multiplying a vector by a matrix, see the [loop cheat sheet](C_Loop_Cheat_Sheet.md). The function is in [tinygpt.cpp](../student/src/tinygpt.cpp).

## 3. Turn attention scores into attention weights

Fix the **query position** $t$. Compare its query $q_t$ with the key $k_j$ at each allowed **key position** $j$. A **dot product** multiplies matching numbers and adds the products. Divide by $\sqrt{n}$ to get the **attention score** $s_{t,j}$, also called the **scaled dot-product score**. Here $n$ is the number of entries in each query or key vector. In TinyGPT, $n=8$.

$$
s_{t,j}=\frac{q_t\cdot k_j}{\sqrt{n}},\qquad 0\le j\le t
$$

In general, **softmax** takes $N$ input scores. The **input score** $a_i$ becomes the **normalized weight** $p_i$. Exponentiate each score, then divide by the sum of all the exponentials. The weights add up to one.

$$
p_i=\frac{\exp(a_i)}{\sum_{j=0}^{N-1}\exp(a_j)},\qquad 0\le i<N
$$

In code, subtract the same maximum score from every input before exponentiating. This scales the numerator and denominator by the same factor, so the weights stay the same and the exponentials stay at most one.

For attention, apply softmax to one query row at a time. The **causal mask** allows the current position and positions to its left. Use only the allowed scores to compute the **maximum allowed score** $m_t$ and the denominator. Each **attention weight** $\alpha_{t,j}$ is the share assigned to the value vector at position $j$. Future positions get zero weight.

$$
m_t=\max_{0\le i\le t} s_{t,i},\qquad
\alpha_{t,j}=
\begin{cases}
\displaystyle\frac{\exp(s_{t,j}-m_t)}
{\sum_{i=0}^{t}\exp(s_{t,i}-m_t)}, & 0\le j\le t,\\[6pt]
0, & j>t.
\end{cases}
$$

**Small example.** For query position 1, suppose the first two positions have scores 2 and 1. Softmax gives them about 73% and 27% of the weight. Position 2 comes after the query, so it receives 0%.

This step calculates its weights from the current message. Use `dot_product()` and `softmax()` inside `self_attention()`. [tinygpt.cpp](../student/src/tinygpt.cpp)

## 4. Mix the values and keep the original input

Multiply each value vector by its attention weight, then add the scaled vectors to get the **context vector** $c_t$. Multiply it by the **output projection matrix** $W_O$. The **residual connection** adds the original input vector $x_t$ to this projected context. The sum is the **hidden state after attention** $h_t$, which goes into the feed-forward layers.

$$
c_t=\sum_{j=0}^{t}\alpha_{t,j}v_j,\qquad h_t=x_t+c_tW_O
$$

**Small example.** Mix $[2,0]$ and $[0,2]$ with shares of $0.75$ and $0.25$ to get $[1.5,0.5]$. Suppose the output projection doubles the first entry, giving $[3,0.5]$. If the original input was $[1,1]$, the residual gives $[4,1.5]$.

Find $W_O$ in `weight_wo` and complete this calculation at the end of `self_attention()`. [weights.h](../student/include/weights.h) · [tinygpt.cpp](../student/src/tinygpt.cpp)

## 5. Apply the feed-forward layers

The **feed-forward** step processes each position separately. The first layer uses weight matrix $W_1$ and bias vector $b_1$ to turn eight numbers into 16. A **bias** is a learned number added to each output entry. **ReLU** replaces negative numbers with zero, giving the **hidden activation vector** $u_t$. The second layer uses $W_2$ and $b_2$ to return to eight numbers. The residual adds $h_t$ to produce the **feed-forward output vector** $z_t$.

$$
\begin{aligned}
u_t &= \operatorname{ReLU}(h_tW_1+b_1),\\
z_t &= h_t+u_tW_2+b_2,\qquad \operatorname{ReLU}(a)=\max(0,a).
\end{aligned}
$$

**Small example.** If a first layer gives $[-2,3]$, ReLU gives $[0,3]$. If a second layer turns that into $[1,-1]$ and the original input was $[2,4]$, the residual gives $[3,3]$.

| Layer | Arrays in [weights.h](../student/include/weights.h) |
|---|---|
| First layer, 8 inputs → 16 outputs | `weight_w1` and `weight_b1` |
| Second layer, 16 inputs → 8 outputs | `weight_w2` and `weight_b2` |

Implement both layers and the residual in `feed_forward()`. [tinygpt.cpp](../student/src/tinygpt.cpp)

## 6. Predict the next token

The **input length** $L$ counts every input token, including `<bos>`. Since positions start at 0, $z_{L-1}$ is the **feed-forward output at the last input position**. At that position, attention can use every token in the input. Use this output to predict the token that comes immediately after the input.

The output layer uses the **output weight matrix** $W_{\mathrm{out}}$ and **output bias vector** $b_{\mathrm{out}}$ to turn $z_{L-1}$ into the **logit vector** $\ell$. Each logit is a raw score for one vocabulary entry. Softmax turns all 18 logits into the **probability vector** $p$, where $p_j$ is the **next-token probability** for vocabulary ID $j$. The operation $\operatorname{arg\,max}$ returns the ID with the highest probability.

$$
\ell=z_{L-1}W_{\mathrm{out}}+b_{\mathrm{out}},\qquad
p=\operatorname{softmax}(\ell),\qquad
\text{predicted ID}=\operatorname*{arg\,max}_{j}p_j
$$

**Small example.** In a two-token vocabulary with “sun” and “rain”, suppose the logits are 0 for “sun” and 2 for “rain”. Softmax gives about 12% and 88%, so the top prediction is “rain”.

Use `weight_wout` and `weight_bout` in `predict_next()`. The function calls the earlier steps and records the probabilities and attention matrix in `ModelOutput`. [weights.h](../student/include/weights.h) · [tinygpt.cpp](../student/src/tinygpt.cpp)

## Follow one prompt from start to finish

Enter `the dragon went to the`. The tokenizer adds `<bos>`, so the positions run from 0 through 5. Follow the last `the` through the calculations. The values below are rounded from the actual model.

| Stage | What to look for |
|---|---|
| Encode | The final `the` has ID 4 and position 5. Its first vector entry comes from adding $0.71524364$ from the token table and $0.33359480$ from the position table, giving about $1.048838$. |
| Calculate Q, K, V | The final `the` supplies $q_5$. At position 2, `dragon` supplies $k_2$ for comparison and $v_2$ for mixing. Their first entries are about $2.005678$, $1.053208$, and $0.835240$, respectively. |
| Score and normalize | The match between positions 5 and 2 has dot product $2.615406$. Divide by $\sqrt{8}$ to get $s_{5,2}\approx 0.924686$. Softmax across positions 0 through 5 assigns `dragon` about $38.5\%$ of the weight. |
| Mix and project | The first entry of $c_5$ is about $0.815837$. After the output projection, its first entry is about $1.735040$. Add the original $1.048838$ to get the first entry of $h_5$, about $2.783878$. |
| Apply feed-forward | At index 1 of the 16-number first-layer output, ReLU turns about $-0.130720$ into zero. The second layer and residual produce $z_5$, whose first entry is about $8.079479$. |
| Predict | The output layer gives `cave` a logit of about $34.056713$. After softmax over all 18 logits, `cave` ranks first at about $99.999\%$. |

**Open the demos.** After extracting the student pack, open `student/demos/embedding.html` from your system's file manager in a web browser. If VS Code shows the HTML source, right-click the editor tab and choose **Open in Integrated Browser** if available. Once the first demo is open in a browser, use its top navigation to switch pages and keep the same prompt.

| Demo | What to select |
|---|---|
| [Embedding](../student/demos/embedding.html) | Inspect position 5 and compare it with position 1. Both are `the`, so you can see which numbers stay the same and which change. |
| [Q/K/V attention](../student/demos/attention.html) | Click **Grow Q, K, V** to reveal all three vectors above each input. Then click **Calculate p₁** to see the first query score and mix the four values. |
