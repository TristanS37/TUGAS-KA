# WolfLearn AI

Aplikasi Streamlit untuk merangkum materi kuliah dan menjawab pertanyaan tentang isinya.

## Menjalankan
1. `pip install -r requirements.txt`
2. Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`, lalu isi `GEMINI_API_KEY`
3. `streamlit run app.py`

## Cara kerja (sesuai laporan Tugas 3)
Materi diekstrak menjadi knowledge base berisi frame, fakta predicate logic, dan relasi antar konsep (R1).
Rangkuman disusun dari knowledge base itu (R2). Untuk tiap pertanyaan, konsep yang ditanyakan dikenali (R3),
fakta dan relasi relevan dicari dengan backward chaining (R4), dan jawaban disusun hanya dari fakta tersebut.
Jika tidak ada fakta yang cocok, aplikasi menyatakan informasinya tidak ada (R5). Pertanyaan lanjutan mengulang
pencarian yang sama (R6).
