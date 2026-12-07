import logging
import os

import streamlit as st

import engine as E

st.set_page_config(page_title="WolfLearn AI", layout="wide")

log = logging.getLogger("wolflearn")
ERR_AI = "Layanan AI belum bisa memproses permintaan ini. Coba lagi sebentar lagi, atau hubungi pengembang aplikasi."
ERR_NO_KEY = "Layanan AI belum dikonfigurasi. Hubungi pengembang aplikasi."

state = st.session_state
for name, default in {"kb": None, "summary": None, "filename": None, "chat": []}.items():
    state.setdefault(name, default)


def api_key() -> str:
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.environ.get("GEMINI_API_KEY", "")


@st.cache_data(show_spinner=False, ttl=3600)
def pick_model(key: str) -> str:
    try:
        return (E.list_models(key) or E.MODELS)[0]
    except Exception:
        return E.MODELS[0]


key = api_key()
model = pick_model(key) if key else E.MODELS[0]

with st.sidebar:
    st.title("WolfLearn AI")
    st.caption("Rangkuman dan tanya jawab seputar materi yang kamu unggah")
    upload = st.file_uploader("Unggah materi", type=["pdf", "docx", "pptx", "txt", "md"])
    pasted = st.text_area("Atau tempel teks materi", height=110)
    run = st.button("Proses materi", type="primary", use_container_width=True,
                    disabled=not (upload or pasted.strip()))
    st.caption(
        "Rangkuman dan jawaban dibuat dengan bantuan AI dan bisa keliru, jadi cek kembali dengan "
        "materi asli atau dosen. WolfLearn AI hanya alat bantu, bukan pengganti dosen atau usaha "
        "belajarmu sendiri. Materi hanya diproses untuk sesi ini."
    )

if run:
    if not key:
        st.sidebar.error(ERR_NO_KEY)
    else:
        try:
            gem = E.Gemini(key, model)
            with st.status("Memproses materi...", expanded=True) as status:
                pdf_bytes = None
                if upload:
                    data = upload.getvalue()
                    text = E.extract_text(upload.name, data)
                    if not text.strip() and upload.name.lower().endswith(".pdf"):
                        st.write("PDF tidak berisi teks (mungkin hasil scan), isinya dibaca langsung oleh AI.")
                        pdf_bytes = data
                    filename = upload.name
                else:
                    text, filename = pasted, "teks_tempel.txt"
                if not text.strip() and not pdf_bytes:
                    raise ValueError("Tidak ada teks yang bisa dibaca dari materi.")
                if len(text) > E.MAX_CHARS:
                    st.write(f"Materi panjang, hanya {E.MAX_CHARS:,} karakter pertama yang diproses.")
                st.write("Membaca materi...")
                kb = E.build_kb(gem, text, pdf_bytes)
                st.write("Menyusun rangkuman...")
                state.summary = E.make_summary(gem, kb, text)
                state.kb, state.filename, state.chat = kb, filename, []
                status.update(label="Materi siap", state="complete")
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            log.exception("proses materi gagal: %s", e)
            st.error(ERR_AI)

if not state.kb:
    st.title("WolfLearn AI")
    st.subheader("Partner belajar untuk memahami materi kuliahmu")
    st.markdown(
        "1. Unggah materi (PDF, PPT, DOCX, atau teks) di sidebar\n"
        "2. Baca rangkumannya\n"
        "3. Tanyakan bagian yang belum kamu pahami. Jawaban hanya diambil dari isi materi."
    )
    st.stop()

kb = state.kb
st.title(kb.dokumen.get("topik") or state.filename)
st.caption(f"Sumber: {state.filename}")

tab_summary, tab_chat = st.tabs(["Rangkuman", "Tanya Jawab"])

with tab_summary:
    st.markdown(state.summary)
    st.download_button("Unduh rangkuman (.md)", state.summary, file_name="rangkuman.md")

with tab_chat:
    st.caption("Jawaban hanya diambil dari materi. Jika tidak ada di materi, akan disampaikan apa adanya.")
    for msg in state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Tanyakan sesuatu tentang materi")
    if question:
        if not key:
            st.error(ERR_NO_KEY)
        else:
            history = list(state.chat)
            state.chat.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Mencari di materi..."):
                    try:
                        result = E.answer_question(E.Gemini(key, model), kb, question, history)
                        state.chat.append({"role": "assistant", "content": result.text})
                    except Exception as e:
                        log.exception("tanya jawab gagal: %s", e)
                        st.error(ERR_AI)
                        state.chat.pop()
            st.rerun()
