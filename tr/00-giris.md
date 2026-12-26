# Ders 0 — Giriş: ggml nedir ve bir fizikçi neden ilgilenmeli?

## ggml ne için yapıldı?

ggml, makine öğrenmesi modellerini sıradan donanımda, yerelde ve az kaynakla çalıştırmak için C ile yazılmış bir tensör kütüphanesidir. Proje sayfası temel özelliklerini şöyle sıralar:

- **Bağımsızlık:** Üçüncü taraf hiçbir kütüphaneye bağlı değildir.
- **Sabit bellek:** Çalışma sırasında yeni bellek ayırmaz (Ders 2'deki bağlam kavramı).
- **Tamsayı nicemleme:** Ağırlıkları 2–8 bite sıkıştırır (Ders 3).
- **Geniş donanım desteği:** CPU'dan çeşitli GPU'lara ve tarayıcıya kadar.
- **Otomatik türev ve optimizasyon:** ADAM ve L-BFGS optimizasyon yöntemleri içerir. L-BFGS, Quantum ESPRESSO'da geometri optimizasyonunda kullanılan BFGS yönteminin bellek dostu akrabasıdır.

ggml'in en bilinen uygulamaları dil modelleri için **llama.cpp** ve konuşmayı yazıya döken **whisper.cpp**'dir. Ama kütüphane yalnızca dil modellerine özgü değildir. Bilimsel kullanıcılar için örneğin R dilinden ggml'e erişen ggmlR paketi CRAN'da yayımlanmıştır.

## Fizikte ve malzeme biliminde ggml

Bu derlemede ggml'in araştırmaya üç farklı yoldan girdiğini gördük.

### 1. Doğrudan sayısal motor olarak: mlip.cpp

[mlip.cpp](https://github.com/peterspackman/mlip.cpp), makine öğrenmeli atomlar arası potansiyelleri (MLIP) ggml üzerinde çalıştıran bağımsız bir C++ uygulamasıdır. Şu anda pet-mad projesindeki PET/uPET modelleriyle enerji, kuvvet ve gerilme hesaplar. Modeller GGUF biçimine çevrilir. Kuvvetler enerjinin türevi olduğundan geri yayılım gerekir; proje bunun için CONCAT ve CLAMP işlemlerine geri yayılım ekleyen değiştirilmiş bir ggml kullanır. Python (ASE), C, C++ ve **Fortran** arayüzleri vardır. Proje henüz pre-alpha aşamasındadır ve yayımlanmış bir makalesi yoktur.

Bu örnek önemli, çünkü ggml'in tensör ve grafik altyapısının atomistik simülasyonda da iş görebileceğini gösteriyor.

### 2. Yerel dil modelleriyle literatür madenciliği

- **Malzeme bilimi:** [Ning 2026](https://doi.org/10.1039/D5DD00482A) beş aracı, 200 makaleden bant aralığı değerlerini çıkarma görevinde karşılaştırdı. Yerel modeller (Llama2:13b, Llama3.1:70b, Qwen2.5:14b) GGUF biçiminde çalıştırıldı. En yüksek kesinliği (%53) yerel Llama3.1:70b düzeneği, en yüksek F-skorunu (%27) Qwen2.5:14b ile çalışan bir düzenek verdi. Ancak tüm yöntemlerde duyarlılık (recall) düşük kaldı. Makale hangi çalışma ortamının ve hangi nicemleme düzeyinin kullanıldığını belirtmiyor.
- [Xiang 2025](https://doi.org/10.1002/mgea.88) (tam metni okunmadı): Yüzey üstü tepkimeler literatürünü yerel bir modelle taradılar ve GPT-4o'ya yakın başarı bildirdiler.
- [Sayeed 2025](https://doi.org/10.26434/chemrxiv-2025-l296q) (tam metni okunmadı; hakemsiz ön baskı), **KnowMat**: Llama 3.1 (8B) ve Llama 3.2 (3B) modellerini Ollama üzerinden çalıştırarak bileşim ve işleme koşullarını sıradan donanımda çıkarıyor.
- **Astronomi:** [de Haan 2025](https://doi.org/10.1038/s41598-025-97131-y) (tam metni okunmadı), AstroSage-8B adlı, astronomi literatürüyle eğitilmiş 8 milyar parametreli bir model tanıtıyor. Geliştiriciler modelin GGUF sürümlerini kendileri yayımlıyor; yani model doğrudan llama.cpp ile dizüstü bir bilgisayarda çalıştırılabiliyor.
- Genel bakış için: [Yang 2026](https://doi.org/10.1039/D5DD00499C) (tam metni okunmadı), malzeme biliminde açık kaynak dil modellerini ele alan bir derleme.

### 3. Yüksek enerji fiziği: aynı fikir, başka araçlar

Bu taramada yüksek enerji fiziğinde (YEF) ggml'in doğrudan kullanıldığı bir çalışma bulamadık. Ama ggml'in temel fikri olan **düşük hassasiyetle hesap**, YEF'te de araştırılıyor:

- [Krause 2026](https://doi.org/10.21468/SciPostPhys.20.2.038) (**BitHEP**), ağırlıkları yalnızca {−1, 0, +1} değerlerini alan BitNet ağlarını üç YEF görevinde sınadı:
  - **Kuark-gluon ayrımı:** Doğruluk 0.839'dan 0.834'e indi; kayıp küçük.
  - **SMEFT parametre kestirimi (regresyon):** Nicemlenen katman sayısı arttıkça başarı belirgin biçimde düştü.
  - **Dedektör simülasyonu (üretim):** Sonuç, ağın hangi kısmının nicemlendiğine bağlı çıktı.

  Yazarlar matris çarpımlarını yine 32/64 bitlik kayan noktayla yaptılar, çünkü mevcut GPU'lar bu düşük hassasiyetleri verimli desteklemiyor. CPU çekirdekleri için Microsoft'un bitnet.cpp projesine atıf yapıyorlar. bitnet.cpp de llama.cpp altyapısı üzerine kurulu. Yani YEF'teki düşük bitli ağlar için verimli CPU çıkarımına giden yol yine ggml ekosisteminden geçiyor.
- [ML-HEQUPP beyaz kitabı](https://arxiv.org/abs/2602.22248) (tam metni okunmadı), parçacık fiziğinin gelecekteki veri hızları için dedektöre yakın, gerçek zamanlı makine öğrenmesi çıkarımını tartışıyor. Burada araçlar farklı (FPGA, ASIC), ama felsefe aynı: Hesabı donanıma olabildiğince yakın ve az kaynakla yapmak.

## Bu kursun yaklaşımı

Bu kurs ggml'i hesaplamalı bir fizikçinin gözüyle anlatıyor. Kavramlar bilimsel hesaplamadan tanıdık örneklerle karşılaştırılıyor: Fortran dizilerinin bellek düzeni, HPC'de bellek yönetimi, ADC nicemleme gürültüsü, Quantum ESPRESSO iş akışları ve iş kuyruğu betikleri.

Ders listesi için depodaki [README](../README.md) dosyasına bakın.

## Kendini sına

1. ggml'in "çalışma sırasında bellek ayırmaz" özelliği, uzun süren bir moleküler dinamik simülasyonunda neden işinize yarardı?
2. BitHEP sonuçlarına göre düşük hassasiyet sınıflandırmada iyi, regresyonda kötü sonuç verdi. Sizce neden? (İpucu: Ders 3'teki Δ²/12 gürültüsünü düşünün.)

## Kaynaklar

- ggml deposu: https://github.com/ggml-org/ggml
- mlip.cpp: https://github.com/peterspackman/mlip.cpp
- ggmlR (CRAN): https://github.com/Zabis13/ggmlR
- bitnet.cpp: https://github.com/microsoft/BitNet
- AstroSage-8B GGUF: https://huggingface.co/AstroMLab/AstroSage-8B-GGUF
- Ning, W., Li, M., Reimers, J. R., Kobayashi, R. (2026). *Digital Discovery.* https://doi.org/10.1039/D5DD00482A
- Xiang, J. et al. (2025). *Materials Genome Engineering Advances.* https://doi.org/10.1002/mgea.88
- Sayeed, Clark, Sparks (2025). *ChemRxiv* (ön baskı). https://doi.org/10.26434/chemrxiv-2025-l296q
- de Haan, T., Ting, Y.-S., Ghosal, T. et al. (2025). *Scientific Reports* 15, 13751. https://doi.org/10.1038/s41598-025-97131-y
- Yang, F., Chen, W., Evans, J. D. (2026). *Digital Discovery.* https://doi.org/10.1039/D5DD00499C
- Krause, C., Wang, D., Winterhalder, R. (2026). *SciPost Physics* 20, 038. https://doi.org/10.21468/SciPostPhys.20.2.038
- Gonski, J., Ott, J. et al. (2026). ML-HEQUPP white paper. https://arxiv.org/abs/2602.22248

> "(tam metni okunmadı)" notu, kaynağın yalnızca özetine dayanıldığını gösterir. Bu kaynakları okuyup doğruladıktan sonra notu kaldırabilirsiniz.
