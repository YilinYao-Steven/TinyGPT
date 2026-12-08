# Setup and troubleshooting

Use a C++20 compiler (G++ or Clang++), `make`, and a POSIX shell. On Windows, use WSL or MSYS2. From the pack's top directory:

```sh
cd student
make
./tinygpt --predict "the dragon went to the"
make test
```

The Windows executable may be named `tinygpt.exe`.

## Command-line modes

Run these commands from `student/`. Keep a multiword prompt in quotes so the shell passes it as one argument.

| Command | What it does |
|---|---|
| `./tinygpt --help` | Lists the modes and how to use them. |
| `./tinygpt --predict "the dragon went to the"` | Shows the three most likely next tokens and their probabilities. |
| `./tinygpt --inspect "the dragon went to the"` | Shows the predictions and the attention matrix. |
| `./tinygpt --compare "the dragon went to the"` | Shows the bigram and Transformer predictions for the same input. |
| `./tinygpt --generate "the dragon"` | Repeatedly appends the highest-scoring eligible token until the model chooses the end marker or fills the context. |
| `./tinygpt` | Starts interactive prediction. Type a prompt and press Enter. Submit a blank line to exit. |

## Common problems

| Symptom | What to check |
|---|---|
| `make: command not found` | Install `make` or use the direct command below. |
| `Cannot load data/stories.txt` | Run from `student/` so the relative path works. |
| Starter tests fail or predictions are uniform | Finish the six TODOs. The starter returns placeholders. |
| `Input too long` | Use at most seven tokens. `<bos>` occupies the eighth position. |
| Probabilities show `nan` | Check array initialization and subtract the maximum before `expf`. |
| Attention on future positions | Normalize only keys `0..t` for query `t`. |

Without `make`, compile from `student/`:

```sh
g++ -std=c++20 -O2 -Iinclude src/main.cpp src/vocab.cpp src/bigram.cpp src/tinygpt.cpp -o tinygpt -lm
```
