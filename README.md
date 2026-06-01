# Ready-to-Used Toba RAG CLI

Folder ini adalah paket siap-pindah untuk menjalankan chatbot RAG destinasi wisata Danau Toba melalui terminal dengan Docker. Paket ini tidak menyertakan web UI.

Versi ini sudah disiapkan agar Ollama berjalan di dalam Docker. Akses GPU NVIDIA dibuat opsional melalui file override terpisah agar stack tetap bisa jalan di CPU saat host belum siap.

Selain mode terminal, folder ini sekarang juga menyediakan UI berbasis Open WebUI yang terhubung ke engine RAG yang sama melalui API OpenAI-compatible lokal.

## Isi Folder

- `chat_rag.py`
  Antarmuka CLI chatbot dengan format jawaban terminal

- `rag_engine.py`
  Engine utama RAG: retrieval Chroma, ranking, guardrail domain, dan integrasi LLM

- `build_chroma_db.py`
  Script untuk membangun index Chroma dari dataset JSON

- `data/dataset_grouped_updated.json`
  Dataset destinasi wisata dan supporting places

- `Dockerfile`
  Image dasar Python untuk build dan run chatbot

- `docker-compose.yml`
  Service Docker untuk build index, chatbot terminal, API RAG, dan Open WebUI

- `requirements-docker.txt`
  Dependency Python yang dibutuhkan jalur CLI

- `rag_api.py`
  API OpenAI-compatible untuk menghubungkan engine RAG ke Open WebUI

## Yang Diterapkan

Sistem ini menerapkan:

- retrieval-augmented generation (RAG)
- vector database Chroma
- embedding lokal dengan `nomic-embed-text`
- local LLM dengan `qwen3:4b`
- ranking hasil berdasarkan lokasi, kategori, dan supporting places
- guardrail untuk menolak pertanyaan di luar domain wisata
- mode jawaban `auto`, `llm`, dan `direct`
- Open WebUI sebagai antarmuka web yang memakai backend RAG yang sama

## Open WebUI

Project ini sekarang mendukung dua cara penggunaan:

- mode terminal melalui `chat_rag.py`
- mode web melalui Open WebUI

Open WebUI di sini tidak menjalankan RAG terpisah. UI hanya menjadi frontend, sedangkan backend RAG tetap berasal dari project ini melalui `rag-api`.

Arsitektur singkat:

- `open-webui`
  UI chat di browser
- `rag-api`
  API OpenAI-compatible lokal yang membungkus `rag_engine.py`
- `ollama`
  Penyedia embedding dan model generatif
- `chroma_db_toba_clean`
  Index retrieval hasil build dari dataset

### Pilihan Model di Open WebUI

Model yang muncul di dropdown Open WebUI:

- `toba-rag-auto`
  RAG + LLM, lalu fallback ke jawaban direct bila model generatif gagal
- `toba-rag-llm`
  RAG + LLM saja
- `toba-rag-direct`
  RAG direct tanpa model generatif

Untuk kondisi host saat ini, mode yang paling aman dipakai adalah:

- `toba-rag-direct`

### Command Menjalankan Open WebUI

Menyalakan service untuk web UI:

```powershell
docker compose up -d ollama rag-api open-webui
```

Menarik model Ollama:

```powershell
docker compose run --rm ollama-pull
```

Membangun index Chroma:

```powershell
docker compose run --rm rag-build
```

Membuka UI:

```text
http://localhost:3000
```

Memeriksa health API backend:

```powershell
Invoke-WebRequest -UseBasicParsing http://localhost:8000/health
```

Melihat daftar model untuk Open WebUI:

```powershell
$headers = @{ Authorization = 'Bearer rag-local-key' }
Invoke-WebRequest -UseBasicParsing -Headers $headers http://localhost:8000/v1/models
```

Menghentikan service web:

```powershell
docker compose stop rag-api open-webui
```

## Prasyarat di Device Baru

Pastikan device baru memiliki:

- Docker Desktop yang aktif
- Backend Docker Desktop menggunakan WSL 2
- GPU NVIDIA yang didukung
- driver NVIDIA yang cukup baru untuk GPU container dan Ollama (minimal seri 531+ untuk Ollama NVIDIA)

Catatan penting untuk Windows:

- Docker Desktop hanya memberi akses GPU ke container Linux jika memakai backend WSL 2
- untuk Ollama NVIDIA, driver host perlu cukup baru; jika GPU tidak terdeteksi dari container, update driver NVIDIA dan jalankan `wsl --update`

Verifikasi awal:

```powershell
docker --version
docker compose version
wsl --status
nvidia-smi
```

Verifikasi GPU dari container:

```powershell
docker run --rm --gpus=all ollama/ollama nvidia-smi
```

Jika command di atas gagal, Docker di device ini belum benar-benar bisa memberikan akses GPU ke container.

Pada device ini, error:

```text
nvidia-container-cli: initialization error: WSL environment detected but no adapters were found
```

menunjukkan masalah host GPU runtime, bukan masalah kode aplikasi. Dari pengecekan lokal:

- WSL 2 aktif
- Docker Desktop aktif
- GPU NVIDIA ada
- tetapi driver NVIDIA host masih `462.62`, terlalu lama untuk jalur GPU Ollama modern

## Parameter Tuning GPU dan Memori

File [.env.example](/D:/ready-to-used/.env.example:1) berisi parameter yang dapat Anda ubah lewat `.env` bila perlu:

- `RAG_ANSWER_MODE=auto`
  Memilih cara menyusun jawaban:
  `auto` = coba LLM lalu fallback ke data RAG,
  `llm` = pakai LLM saja,
  `direct` = lewati LLM dan jawab langsung dari data RAG
- `OLLAMA_CONTEXT_LENGTH=2048`
  Menjaga pemakaian VRAM lebih rendah dibanding default yang lebih besar
- `OLLAMA_MAX_LOADED_MODELS=1`
  Mencegah Ollama menahan banyak model sekaligus di VRAM
- `OLLAMA_NUM_PARALLEL=1`
  Menghindari pembesaran kebutuhan memori karena request paralel
- `OLLAMA_KEEP_ALIVE=30m`
  Menjaga model tetap loaded agar query berikutnya lebih cepat
- `CUDA_VISIBLE_DEVICES=0`
  Memaksa penggunaan GPU NVIDIA pertama di device ini

Untuk RTX 3050 Laptop 4 GB, nilai di atas adalah baseline konservatif. Naikkan context hanya jika VRAM masih longgar.

## Cara Menyalin ke Device Baru

Ada dua cara yang disarankan:

1. Clone dari GitHub di device baru
2. Copy folder project secara manual

Jika memakai GitHub:

```powershell
git clone https://github.com/codenameyizzz/ready-to-use.git
cd ready-to-use
```

Jika memakai copy manual, yang perlu dibawa adalah:

- `data/`
- `build_chroma_db.py`
- `chat_rag.py`
- `rag_engine.py`
- `rag_api.py`
- `Dockerfile`
- `docker-compose.yml`
- `docker-compose.gpu.yml`
- `requirements-docker.txt`
- `.env.example`
- `.dockerignore`
- `.gitignore`
- `README.md`

Yang opsional untuk dibawa:

- `README-copy.md`
  hanya salinan pembanding README, tidak dibutuhkan untuk runtime

Tidak perlu membawa:

- `rag-env`
- `.git`
  tidak wajib bila hanya ingin menjalankan project
- `__pycache__/`
- `*.pyc`
- `chroma_db_toba_clean/`
- `chroma_db_toba_rag/`
- `vector_db_toba_rag.json`
- folder model lokal lama seperti `Qwen3-4B/`
- cache lokal seperti `ollama_storage/`
- file `.env` dari device lama jika ingin set ulang konfigurasi per device

Alasannya:

- index Chroma bisa dibangun ulang dari dataset
- model Ollama akan di-pull ulang ke volume Docker pada device baru
- cache Python dan artefak lokal hanya memperbesar ukuran copy

### Setup Device Baru Setelah File Sudah Dipindahkan

Masuk ke folder project:

```powershell
cd path\\ke\\ready-to-use
```

Bila ingin memakai konfigurasi lokal, buat `.env` dari `.env.example`:

```powershell
Copy-Item .env.example .env
```

Lalu sesuaikan bila perlu:

- `RAG_ANSWER_MODE`
- `OLLAMA_GEN_MODEL`
- `OLLAMA_EMBED_MODEL`
- `OPEN_WEBUI_PORT`
- `RAG_API_PORT`

### Urutan Setup Minimum di Device Baru

Urutan yang aman:

1. Pastikan Docker Desktop aktif
2. Masuk ke folder project
3. Build image backend
4. Nyalakan service `ollama`
5. Pull model Ollama
6. Bangun Chroma DB
7. Jalankan CLI atau Open WebUI

Command-nya:

```powershell
docker compose build
docker compose up -d ollama
docker compose run --rm ollama-pull
docker compose run --rm rag-build
```

### Menjalankan di Device Baru: CLI

Untuk chatbot terminal:

```powershell
docker compose run --rm rag-app
```

Atau langsung pilih mode tertentu:

```powershell
docker compose run --rm rag-app --mode direct
docker compose run --rm rag-app --mode llm
docker compose run --rm rag-app --mode auto
```

### Menjalankan di Device Baru: Open WebUI

Untuk UI web:

```powershell
docker compose up -d rag-api open-webui
```

Lalu buka:

```text
http://localhost:3000
```

Urutan praktis untuk mode web dari nol:

```powershell
docker compose build
docker compose up -d ollama
docker compose run --rm ollama-pull
docker compose run --rm rag-build
docker compose up -d rag-api open-webui
```

### Verifikasi Setelah Setup di Device Baru

Cek API backend:

```powershell
Invoke-WebRequest -UseBasicParsing http://localhost:8000/health
```

Cek model yang tersedia untuk Open WebUI:

```powershell
$headers = @{ Authorization = 'Bearer rag-local-key' }
Invoke-WebRequest -UseBasicParsing -Headers $headers http://localhost:8000/v1/models
```

Jika Anda memakai GPU, cek apakah container model benar-benar masuk ke GPU:

```powershell
docker compose exec ollama ollama ps
```

### Jika Hanya Ingin Menjalankan, Bukan Mengembangkan

Yang paling sederhana di device baru adalah:

- clone repo
- jalankan `docker compose build`
- jalankan `docker compose up -d ollama`
- jalankan `docker compose run --rm ollama-pull`
- jalankan `docker compose run --rm rag-build`
- pilih salah satu:
  - `docker compose run --rm rag-app`
  - `docker compose up -d rag-api open-webui`

## Struktur Operasional

Container Docker di folder ini sekarang menjalankan tiga peran:

- `ollama`
  Server model lokal di dalam container
- `ollama-pull`
  Service helper untuk menarik model yang dibutuhkan ke volume Ollama
- `rag-build`, `rag-app`, dan `rag-api`
  Process Python yang memakai API Ollama internal melalui `http://ollama:11434`
- `open-webui`
  UI web yang terhubung ke `rag-api` melalui protokol OpenAI-compatible

Artinya:

- embedding diproses oleh service `ollama`
- LLM `qwen3:4b` juga diproses oleh service `ollama`
- jika compose dijalankan dengan override GPU dan host siap, inferensi akan berjalan di GPU
- model tersimpan persisten di volume Docker `ollama_data`
- Open WebUI tidak menjalankan RAG terpisah; ia memakai engine RAG proyek ini melalui `rag-api`

## Langkah Menjalankan

Masuk ke folder `ready-to-used`:

```powershell
cd path\\ke\\ready-to-used
```

### 1. Nyalakan service Ollama

Mode CPU biasa:

```powershell
docker compose up -d ollama
```

Mode GPU:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d ollama
```

### 2. Tarik model Ollama ke volume Docker

```powershell
docker compose run --rm ollama-pull
```

Jika `RAG_ANSWER_MODE=direct`, service ini hanya akan menarik model embedding dan melewati model generatif.

### 3. Build image Docker

```powershell
docker compose build
```

### 4. Bangun Chroma DB dari dataset

```powershell
docker compose run --rm rag-build
```

Output sukses akan menampilkan baris seperti:

```text
Selesai rebuild Chroma DB.
- Dokumen sumber: 294
- Dokumen tersimpan: 294
```

### 5. Jalankan chatbot di terminal

```powershell
docker compose run --rm rag-app
```

Saat start, CLI akan menampilkan menu mode jawaban:

- `auto`
- `llm`
- `direct`

Tekan Enter untuk memakai default dari `RAG_ANSWER_MODE`.

Anda juga bisa memilih mode langsung dari command line:

```powershell
docker compose run --rm rag-app --mode llm
docker compose run --rm rag-app --mode direct
docker compose run --rm rag-app --mode auto
```

Jika Anda ingin melewati menu interaktif dan memakai default dari environment:

```powershell
docker compose run --rm rag-app --no-mode-prompt
```

### 5a. Memilih mode jawaban

Atur `RAG_ANSWER_MODE` di file `.env`:

```dotenv
RAG_ANSWER_MODE=auto
```

Pilihan:

- `auto`
  Coba hasilkan jawaban lewat LLM, lalu fallback ke jawaban terstruktur dari dataset bila gagal
- `llm`
  Pakai LLM saja; jika model gagal, aplikasi akan mengembalikan pesan error mode
- `direct`
  Jawab langsung dari data hasil retrieval Chroma tanpa model generatif

CLI akan memakai nilai `RAG_ANSWER_MODE` sebagai default, tetapi argumen `--mode` akan mengalahkannya.

### 5b. Jalankan API RAG untuk Open WebUI

```powershell
docker compose up -d rag-api
```

API ini menyediakan endpoint OpenAI-compatible di:

```text
http://localhost:8000/v1
```

Endpoint yang paling penting:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`

Model yang diekspos ke Open WebUI:

- `toba-rag-auto`
- `toba-rag-llm`
- `toba-rag-direct`

Ketiga model itu semuanya memakai retrieval Chroma. Perbedaannya hanya pada cara jawaban akhir disusun.

### 5c. Jalankan Open WebUI

```powershell
docker compose up -d open-webui
```

Lalu buka:

```text
http://localhost:3000
```

Pada startup pertama, buat akun admin Open WebUI. Setelah itu, koneksi OpenAI-compatible akan mengarah ke `rag-api` melalui environment:

- `OPENAI_API_BASE_URL=http://rag-api:8000/v1`
- `OPENAI_API_KEY=<RAG_API_KEY>`

Jika daftar model belum muncul di UI, buka Admin Settings -> Connections dan verifikasi koneksi OpenAI-compatible tersebut.

## Notes Open WebUI

Open WebUI di project ini bukan menjalankan RAG miliknya sendiri. UI hanya menjadi frontend chat, sedangkan retrieval dan penyusunan jawaban tetap diproses oleh backend lokal project ini:

- `open-webui`
  UI chat di browser
- `rag-api`
  API OpenAI-compatible lokal yang membungkus `rag_engine.py`
- `ollama`
  Penyedia embedding dan model generatif
- `chroma_db_toba_clean`
  Index retrieval dari dataset wisata

Alur sederhananya:

1. User mengirim chat dari Open WebUI
2. Open WebUI meneruskan request ke `rag-api`
3. `rag-api` memanggil engine RAG project ini
4. Engine melakukan retrieval ke Chroma
5. Jawaban akhir disusun sesuai model yang dipilih di UI

### Pilihan Model di Open WebUI

Saat Anda membuka dropdown model di Open WebUI, model yang muncul mewakili mode jawaban berikut:

- `toba-rag-auto`
  RAG + LLM, lalu fallback ke jawaban direct bila model generatif gagal
- `toba-rag-llm`
  RAG + LLM saja
- `toba-rag-direct`
  RAG direct tanpa model generatif

Untuk kondisi host saat ini, model yang paling aman dipakai adalah:

- `toba-rag-direct`

Karena `qwen3:4b` belum stabil di memori Docker Desktop host ini, `toba-rag-llm` dan `toba-rag-auto` bisa terpengaruh.

### Notes Penggunaan Open WebUI

- Pada saat pertama kali membuka `http://localhost:3000`, buat akun admin terlebih dahulu
- Jika UI terlihat lama merespons pada boot pertama, itu normal karena Open WebUI sedang menjalankan migrasi database dan download asset internal
- Jika model tidak muncul di dropdown, cek koneksi di Admin Settings -> Connections
- Jika Anda mengganti `RAG_API_KEY`, `OPENAI_API_BASE_URL`, atau `RAG_API_MODEL_PREFIX`, refresh konfigurasi koneksi dari panel admin Open WebUI

### Command Open WebUI

Menjalankan service minimum untuk UI:

```powershell
docker compose up -d ollama rag-api open-webui
```

Menarik model Ollama:

```powershell
docker compose run --rm ollama-pull
```

Membangun index Chroma:

```powershell
docker compose run --rm rag-build
```

Membuka UI di browser:

```text
http://localhost:3000
```

Memeriksa API backend:

```powershell
Invoke-WebRequest -UseBasicParsing http://localhost:8000/health
```

Melihat daftar model yang tersedia untuk Open WebUI:

```powershell
$headers = @{ Authorization = 'Bearer rag-local-key' }
Invoke-WebRequest -UseBasicParsing -Headers $headers http://localhost:8000/v1/models
```

Menghentikan UI dan backend web:

```powershell
docker compose stop rag-api open-webui
```

Menghapus container web yang sedang berjalan:

```powershell
docker compose rm -sf rag-api open-webui
```

### Command CLI

Menjalankan chatbot terminal dengan prompt mode:

```powershell
docker compose run --rm rag-app
```

Menjalankan chatbot terminal langsung ke mode `direct`:

```powershell
docker compose run --rm rag-app --mode direct
```

Menjalankan chatbot terminal langsung ke mode `llm`:

```powershell
docker compose run --rm rag-app --mode llm
```

### 6. Verifikasi model benar-benar masuk ke GPU

```powershell
docker compose exec ollama ollama ps
```

Periksa kolom `PROCESSOR`:

- `100% GPU` berarti model sepenuhnya masuk ke GPU
- `100% CPU` berarti GPU belum terpakai
- campuran `CPU/GPU` berarti model tidak sepenuhnya muat di VRAM

## Query Contoh

Contoh query yang sesuai:

- `Berikan rekomendasi tempat wisata di Balige beserta restoran halal di sekitarnya`
- `Rekomendasikan wisata alam di Tarutung dan restoran di sekitarnya`
- `Berikan rekomendasi wisata di Samosir beserta hotel di sekitarnya`

Contoh query yang akan ditolak:

- `Siapa presiden Indonesia`
- `Dimana letak RM Lapo Jior`
- `Coba rekomendasikan laptop untuk coding`

## Cara Rebuild Jika Dataset Berubah

Jika Anda mengubah `data/dataset_grouped_updated.json`, jalankan ulang:

```powershell
docker compose run --rm rag-build
```

## Catatan Penting

- Folder ini memang difokuskan untuk mode terminal
- Chroma DB akan dibangun lokal di folder ini setelah command `rag-build`
- Jika model generatif gagal termuat, sistem akan fallback ke jawaban template statis
- Jika `RAG_ANSWER_MODE=llm`, aplikasi tidak akan fallback ke jawaban direct
- Untuk Open WebUI, model `toba-rag-llm` = RAG + LLM, `toba-rag-auto` = RAG + LLM lalu fallback direct, `toba-rag-direct` = RAG tanpa LLM
- Jika `docker compose exec ollama ollama ps` menunjukkan `100% CPU`, penyebab paling umum adalah driver GPU host, WSL 2, atau dukungan GPU Docker Desktop belum siap
- Jika VRAM penuh pada RTX 3050 4 GB, turunkan `OLLAMA_CONTEXT_LENGTH` dan pertahankan `OLLAMA_MAX_LOADED_MODELS=1`
- Untuk device ini, langkah pertama yang paling masuk akal adalah update driver NVIDIA terlebih dahulu, lalu ulangi uji `docker run --rm --gpus=all ollama/ollama nvidia-smi`
- Jika Open WebUI sudah pernah start dan Anda mengganti `OPENAI_API_BASE_URL` atau `OPENAI_API_KEY`, perubahan itu bisa perlu diverifikasi ulang dari panel admin karena Open WebUI menyimpan konfigurasi persisten
- Pada startup pertama, Open WebUI dapat terlihat lambat atau `unhealthy` sementara karena menjalankan migrasi database dan download asset/model internal terlebih dahulu
- Pada host ini, `qwen3:4b` gagal stabil di dalam Docker Desktop ketika memori VM Linux hanya sekitar 3.7 GiB; naikkan alokasi memory Docker Desktop atau ganti `OLLAMA_GEN_MODEL` ke model yang lebih kecil bila ingin mode `toba-rag-llm` berjalan konsisten

## Command Ringkas

Build image:

```powershell
docker compose up -d ollama
docker compose run --rm ollama-pull
docker compose build
```

Mode GPU:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d ollama
docker compose run --rm ollama-pull
docker compose build
```

Build Chroma:

```powershell
docker compose run --rm rag-build
```

Jalankan chatbot:

```powershell
docker compose run --rm rag-app
```

Jalankan API + Open WebUI:

```powershell
docker compose up -d rag-api open-webui
```
