// Lesson 2: a minimal ggml matrix multiplication.
//
// Verified on Google Colab with ggml 1.3.0 (commit 1b7fc2e).
// Build instructions and expected output: see README.md in this folder.

#include "ggml.h"
#include "ggml-cpu.h"
#include <stdio.h>

int main(void) {
    // 1. Reserve one memory block up front
    struct ggml_init_params params = {
        .mem_size   = 16 * 1024 * 1024,  // 16 MiB
        .mem_buffer = NULL,
        .no_alloc   = false,
    };
    struct ggml_context * ctx = ggml_init(params);

    // 2. Define tensors: ne[0] is the contiguous (fastest) dimension
    //    a: ne = [K=2, M=3]  -> 3 rows of 2 elements
    //    b: ne = [K=2, N=4]  -> 4 rows of 2 elements
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 3);
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 4);

    float * pa = (float *) a->data;
    float * pb = (float *) b->data;
    for (int i = 0; i < 6; i++) pa[i] = (float) i;
    for (int i = 0; i < 8; i++) pb[i] = 1.0f;

    // 3. Describe the computation (nothing is computed yet)
    struct ggml_tensor * c = ggml_mul_mat(ctx, a, b);  // c: ne = [3, 4]

    // 4. Build the graph and run it on 4 CPU threads
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    ggml_graph_compute_with_ctx(ctx, gf, 4);

    // 5. Print the result: c is N=4 rows of M=3 elements (C = B * A^T)
    float * pc = (float *) c->data;
    for (int n = 0; n < 4; n++) {
        for (int m = 0; m < 3; m++) {
            printf("%6.1f ", pc[n * 3 + m]);
        }
        printf("\n");
    }

    ggml_free(ctx);
    return 0;
}
