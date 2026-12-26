# Lesson 2 — Building `mul_mat.c`

Tested on Google Colab with ggml 1.3.0 (commit `1b7fc2e`).

## 1. Build ggml

```bash
git clone https://github.com/ggml-org/ggml.git
cmake -B ggml/build -S ggml
cmake --build ggml/build --config Release -j
```

## 2. Compile and run the example

Since the backend split, the CPU code lives in its own library, so link `ggml`, `ggml-base` and `ggml-cpu` together:

```bash
gcc -O2 mul_mat.c \
    -Iggml/include \
    -Lggml/build/src -lggml -lggml-base -lggml-cpu \
    -lm -lpthread -Wl,-rpath,ggml/build/src \
    -o mul_mat
./mul_mat
```

## Expected output

`a` holds the rows `[0 1]`, `[2 3]`, `[4 5]` and every row of `b` is `[1 1]`. Since `C = B · Aᵀ`, each of the 4 rows of `c` contains the row sums of `a`:

```
   1.0    5.0    9.0
   1.0    5.0    9.0
   1.0    5.0    9.0
   1.0    5.0    9.0
```
