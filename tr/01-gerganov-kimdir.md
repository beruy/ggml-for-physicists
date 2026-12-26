# Ders 1 — Georgi Gerganov kimdir?

## Zaman çizelgesi

- **2022 — whisper.cpp:** OpenAI'nin Whisper konuşma tanıma modelinin C/C++ uygulaması; llama.cpp'den önce gelir.
- **Mart 2023 — llama.cpp:** Meta'nın LLaMA modeli sızdıktan yaklaşık bir hafta sonra başladı. Yalın C/C++ ile yazıldı ve doğrudan işlemcide çalışır. Amaç: dev bir dil modelini sıradan bir MacBook'ta, 4 bitlik nicemleme ile çalıştırmak.
- **Haziran 2023 — ggml.ai:** Sofya'da (Bulgaristan) kuruldu; ön tohum yatırımcıları Nat Friedman ve Daniel Gross.
- **20 Şubat 2026 — Hugging Face:** Gerganov, Xuan-Son Nguyen ve Aleksander Grygier tam zamanlı olarak Hugging Face'e geçti. Projeler MIT lisansıyla açık kaynak kalmaya devam ediyor.
- **2026 — Sürüm 1.0'lar:** llama.cpp 1.0'a ulaştı; Nvidia, AMD, Qualcomm, Arm, IBM ve Intel test sunucuları için donanım sağlıyor. Kasım 2026'da ggml 1.0 çıktı: eski API'ler temizlendi, FP8 desteği ve YaRN uzun bağlam ayarları eklendi.

## Yaklaşım: "Donanıma yakın, bağımlılıksız"

Gerganov büyük çerçevelere (PyTorch, CUDA araç zinciri) dayanmak yerine her şeyi sıfırdan, derlenince tek başına çalışan C koduyla yazar. Sonuç: Aynı kod Mac'te, Android telefonda, Raspberry Pi'de ve tarayıcıda çalışabilir. Ollama ve LM Studio gibi popüler araçlar da arka planda llama.cpp kullanır.

Proje bir topluluk işidir, ama ağırlık hâlâ kurucusundadır: Ocak 2026 itibarıyla en çok commit Gerganov'a aittir.

**Fizikçi gözüyle bir benzetme:** Quantum ESPRESSO'yu "her şey dahil" bir paket yerine yalnızca BLAS ile ve kendi yazdığınız çekirdeklerle kurduğunuzu düşünün. Kurulum zahmetlidir, ama ne olup bittiğini satır satır bilirsiniz ve kodu her makineye taşıyabilirsiniz. llama.cpp'nin ruhu budur.

## Kazançlar ve bedeller

- **Kazanılanlar:** Taşınabilirlik, düşük bellek ve başlangıç maliyeti, tek bir çalıştırılabilir dosya, her bayt üzerinde denetim.
- **Bedeller:** Hazır otomatik türev ve eğitim araçları yoktur. Her yeni model mimarisi elle yeniden yazılır, bu yüzden yeni modellere destek gecikebilir. Her donanım için çekirdekler ayrı yazılır. Hugging Face ile birleşmenin hedeflerinden biri de transformers ile ggml ekosistemleri arasındaki uyumu artırmaktır.

## Kendini sına

Gerganov büyük bir Python çerçevesi yerine neden yalın C'yi seçti? Kazandığı ve kaybettiği birer özellik söyleyin.

## Kaynaklar

- Simon Willison, "ggml.ai joins Hugging Face to ensure the long-term progress of Local AI" (20 Şubat 2026): https://simonwillison.net/2026/Feb/20/ggmlai-joins-hugging-face/
- DeepLearning.AI, The Batch, "llama.cpp Makes It Official": https://www.deeplearning.ai/the-batch/llama-cpp-makes-it-official/
- awesomeagents.ai, "llama.cpp Creator Joins Hugging Face": https://awesomeagents.ai/news/ggml-llama-cpp-joins-hugging-face/
- wikidocs.net, "ggml v1.0.0" (Kasım 2026): https://wikidocs.net/blog/@jaehong/37128/
