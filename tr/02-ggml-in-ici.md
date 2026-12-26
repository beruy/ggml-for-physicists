# Ders 2 — ggml: Tensör kütüphanesinin içi

ggml, tensör işlemlerini bir hesaplama grafiğine dizip çalıştıran bir C kütüphanesidir. llama.cpp ve whisper.cpp bunun üzerinde çalışır. Geliştirmenin çoğu llama.cpp deposunda yapılır; ggml deposu bu değişiklikleri "sync : llama.cpp" commit'leriyle alır.

## Dört temel kavram

### 1. Bağlam (context): Bellek baştan ayrılır

`ggml_init` en başta tek bir bellek bloğu ayırır. Tensörler bu bloğun içine yerleştirilir; hesap sırasında `malloc` çağrılmaz. HPC kodlarındaki "belleği başta ayır, döngüde dokunma" alışkanlığının aynısıdır.

### 2. Tensör: `ne` ve `nb`

- Bir tensörün en fazla 4 boyutu olabilir.
- `ne[i]`: i. boyuttaki eleman sayısı. `nb[i]`: o boyutta bir adım atmanın bayt karşılığı (stride).
- **`ne[0]` bellekte en hızlı değişen boyuttur.** Bu, Fortran'ın sütun öncelikli (column-major) düzenine benzer: QE'deki `a(i,j)` dizisinde `i` en hızlı değişir.
- `ggml_view`, `ggml_reshape` ve `ggml_permute` veriyi kopyalamaz; yalnızca `ne` ve `nb` değerlerini değiştirir (NumPy'daki strides gibi).

### 3. Hesaplama grafiği: Tembel değerlendirme

`ggml_add` ya da `ggml_mul_mat` çağrıldığında hiçbir sayı hesaplanmaz; grafiğe yalnızca bir düğüm eklenir. Hesap, grafik çalıştırıldığında yapılır. Önce bütün iş akışını yazıp sonra tek seferde gönderdiğiniz bir Slurm betiği gibi düşünebilirsiniz.

### 4. Arka uçlar (backends)

Aynı grafik CPU (AVX, NEON), CUDA, Metal, Vulkan, SYCL, HIP, OpenCL ve WebGPU üzerinde çalışabilir. Model kodu hangi donanımda çalıştığını bilmez; arka uç zamanlayıcısı (scheduler) işi dağıtır.

## Kod örneği

Tam program: [`code/lesson-02/mul_mat.c`](../code/lesson-02/mul_mat.c)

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

## `ggml_mul_mat` tuzağı

- İki tensörün `ne[0]` değeri ortaktır (iç boyut K).
- Sonucun `ne` değeri `[a.ne[1], b.ne[1]]` olur.
- Satır düzeninde yazarsak işlem alışılmış `A · B` değil, **C = B · Aᵀ** olur. Bu düzen, ağırlık matrisini (A) bellekte satır satır, girdi vektörlerini (B) yan yana tutmayı kolaylaştırır.

## Kendini sına

1. `ne = [4096, 32000]` olan bir F32 tensör bellekte yaklaşık kaç MiB yer kaplar?
2. `a` için `ne = [64, 10]`, `b` için `ne = [64, 3]` ise `ggml_mul_mat(ctx, a, b)` sonucunun `ne` değeri nedir?
3. `ggml_mul_mat` satırı çalıştığında neden hiçbir sayı hesaplanmaz? Bu tasarım neyi mümkün kılar?
