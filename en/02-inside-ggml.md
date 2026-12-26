# Lesson 2 — ggml: Inside the tensor library

ggml is a C library that arranges tensor operations into a computation graph and runs them. llama.cpp and whisper.cpp are built on it. Most development happens in the llama.cpp repository; the ggml repository pulls in those changes through "sync : llama.cpp" commits.

## Four core concepts

### 1. Context: Memory is reserved up front

`ggml_init` reserves a single block of memory at the start. Tensors are placed inside this block; no `malloc` is called during the computation. It is the same habit as in HPC codes: "allocate memory at the start, don't touch it inside the loop."

### 2. Tensors: `ne` and `nb`

- A tensor can have at most 4 dimensions.
- `ne[i]`: the number of elements along dimension i. `nb[i]`: the number of bytes for one step along that dimension (the stride).
- **`ne[0]` is the dimension that varies fastest in memory.** This resembles Fortran's column-major layout: in the QE array `a(i,j)`, `i` varies fastest.
- `ggml_view`, `ggml_reshape` and `ggml_permute` do not copy data; they only change the `ne` and `nb` values (like strides in NumPy).

### 3. Computation graph: Lazy evaluation

When `ggml_add` or `ggml_mul_mat` is called, no number is computed; only a node is added to the graph. The computation happens when the graph is run. Think of it as a Slurm script: you first write out the whole workflow, then submit it in one go.

### 4. Backends

The same graph can run on the CPU (AVX, NEON), CUDA, Metal, Vulkan, SYCL, HIP, OpenCL and WebGPU. The model code does not know which hardware it runs on; the backend scheduler distributes the work.

## Code example

Full program: [`code/lesson-02/mul_mat.c`](../code/lesson-02/mul_mat.c)

```c
// a: ne = [K=2, M=3], b: ne = [K=2, N=4]
struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 3);
struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 4);

// Only adds a node to the graph; nothing is computed yet
struct ggml_tensor * c = ggml_mul_mat(ctx, a, b);  // c: ne = [3, 4]

// Build the graph and run it on 4 CPU threads
struct ggml_cgraph * gf = ggml_new_graph(ctx);
ggml_build_forward_expand(gf, c);
ggml_graph_compute_with_ctx(ctx, gf, 4);
```

## The `ggml_mul_mat` trap

- The two tensors share the same `ne[0]` (the inner dimension K).
- The result has `ne = [a.ne[1], b.ne[1]]`.
- Written in row-major terms, the operation is not the familiar `A · B` but **C = B · Aᵀ**. This layout makes it easy to keep the weight matrix (A) row by row in memory and the input vectors (B) side by side.

## Check yourself

1. Roughly how many MiB does an F32 tensor with `ne = [4096, 32000]` take in memory?
2. If `a` has `ne = [64, 10]` and `b` has `ne = [64, 3]`, what is the `ne` of the result of `ggml_mul_mat(ctx, a, b)`?
3. Why is no number computed when the `ggml_mul_mat` line runs? What does this design make possible?
