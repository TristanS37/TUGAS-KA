"""Mesin WolfLearn AI: ekstraksi materi, knowledge base, rangkuman, dan tanya jawab."""
import difflib
import io
import json
import re
import time
from dataclasses import dataclass, field

MAX_CHARS = 120_000
MODELS = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]

SYSTEM_INSTRUCTION = (
    "Kamu adalah WolfLearn AI, asisten belajar mahasiswa. Jawab dalam bahasa Indonesia yang "
    "jelas dan sederhana. Jangan mengarang: jika sesuatu tidak ada di materi, katakan tidak ada."
)

NOT_FOUND_MSG = (
    "Informasi itu tidak ditemukan di materi yang diunggah, jadi saya tidak akan mengarang "
    "jawabannya. Coba ubah pertanyaannya, pakai istilah seperti di materi, atau unggah materi "
    "yang memuat topik tersebut."
)

STRUCTURAL = ("bagian_dari", "jenis_dari", "adalah", "terdiri_dari")


class GeminiError(RuntimeError):
    pass


# ---------------------------------------------------------------- baca file
def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        pages = []
        for i, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
            t = (page.extract_text() or "").strip()
            if t:
                pages.append(f"[Halaman {i}]\n{t}")
        return "\n\n".join(pages)

    if name.endswith(".docx"):
        import docx

        doc = docx.Document(io.BytesIO(data))
        lines = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    lines.append(" | ".join(cells))
        return "\n".join(lines)

    if name.endswith(".pptx"):
        from pptx import Presentation

        slides = []
        for i, slide in enumerate(Presentation(io.BytesIO(data)).slides, 1):
            parts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    parts.append(shape.text_frame.text)
                if getattr(shape, "has_table", False) and shape.has_table:
                    for row in shape.table.rows:
                        parts.append(" | ".join(c.text for c in row.cells))
            if slide.has_notes_slide:
                parts.append(slide.notes_slide.notes_text_frame.text)
            body = "\n".join(p for p in parts if p.strip())
            if body:
                slides.append(f"[Slide {i}]\n{body}")
        return "\n\n".join(slides)

    if name.endswith((".txt", ".md")):
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            return data.decode("latin-1")

    raise ValueError("Format file tidak didukung. Gunakan PDF, DOCX, PPTX, TXT, atau MD.")


# ---------------------------------------------------------------- klien model
def clean_key(key: str) -> str:
    return (key or "").strip().strip("\"'").strip()


def list_models(api_key: str) -> list[str]:
    from google import genai

    client = genai.Client(api_key=clean_key(api_key))
    skip = ("embedding", "tts", "image", "live", "audio", "robotics", "computer")
    names = []
    for m in client.models.list():
        name = (m.name or "").replace("models/", "")
        actions = getattr(m, "supported_actions", None) or []
        if name.startswith("gemini") and "generateContent" in actions and not any(s in name for s in skip):
            names.append(name)

    def order(n):
        kind = 0 if "flash-lite" in n else 1 if "flash" in n else 2
        nums = re.findall(r"\d+(?:\.\d+)?", n)
        return (kind, -float(nums[0]) if nums else 0, n)

    return sorted(set(names), key=order)


class Gemini:
    def __init__(self, api_key: str, model: str = MODELS[0]):
        from google import genai

        key = clean_key(api_key)
        if not key:
            raise GeminiError("API key kosong.")
        self.client = genai.Client(api_key=key)
        self.model = model

    def generate(self, prompt: str, json_mode: bool = False, temperature: float = 0.3,
                 pdf_bytes: bytes | None = None, retries: int = 3) -> str:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=temperature,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        contents = []
        if pdf_bytes:
            contents.append(types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"))
        contents.append(prompt)

        error = None
        for attempt in range(retries):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                if (resp.text or "").strip():
                    return resp.text.strip()
                error = GeminiError("respons kosong")
            except Exception as e:
                error = e
                if any(c in str(e) for c in ("400", "401", "403", "404")):
                    raise GeminiError(str(e)) from e
            time.sleep(1.5 * (attempt + 1))
        raise GeminiError(str(error))

    def generate_json(self, prompt: str, **kw):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", self.generate(prompt, json_mode=True, **kw).strip())
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"(\{.*\}|\[.*\])", raw, flags=re.S)
            if not m:
                raise GeminiError("respons bukan JSON yang valid")
            return json.loads(m.group(1))


# ---------------------------------------------------------------- knowledge base
def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).strip()


def snake(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_") or "berhubungan_dengan"


@dataclass
class KnowledgeBase:
    dokumen: dict = field(default_factory=dict)  # frame dokumen
    konsep: list = field(default_factory=list)   # frame konsep
    fakta: list = field(default_factory=list)    # fakta + predicate logic

    def concept_names(self) -> list[str]:
        return [k["nama"] for k in self.konsep]

    def find_concept(self, text: str, cutoff: float = 0.72) -> str | None:
        t = normalize(text)
        if not t:
            return None
        best, best_score = None, 0.0
        for k in self.konsep:
            for alt in [k["nama"], *k.get("alias", [])]:
                a = normalize(alt)
                if not a:
                    continue
                if a == t:
                    return k["nama"]
                if t in a.split() or a in t.split():
                    score = 0.9
                elif len(a) > 3 and (a in t or t in a):
                    score = 0.85
                else:
                    score = difflib.SequenceMatcher(None, t, a).ratio()
                if score > best_score:
                    best, best_score = k["nama"], score
        return best if best_score >= cutoff else None

    def to_json(self) -> str:
        return json.dumps({"dokumen": self.dokumen, "konsep": self.konsep, "fakta": self.fakta},
                          ensure_ascii=False, indent=2)


KB_PROMPT = """Analisis materi kuliah berikut dan bangun knowledge base dalam JSON dengan struktur:

{{
  "dokumen": {{"topik": "topik utama", "mata_kuliah": "perkiraan mata kuliah", "ringkasan_singkat": "1-2 kalimat"}},
  "konsep": [{{"nama": "istilah di materi", "alias": ["singkatan atau sinonim"],
              "definisi_ringkas": "1 kalimat dari materi", "sumber": "halaman/slide/bagian"}}],
  "fakta": [{{"id": "F1", "kalimat": "fakta 1 kalimat dari materi", "predikat": "nama_relasi_snake_case",
             "argumen": ["Konsep A", "Konsep B atau nilai"], "sumber": "halaman/slide/bagian"}}]
}}

Aturan:
- 8 sampai 30 konsep terpenting dan 12 sampai 60 fakta, hanya dari isi materi.
- Jika argumen berupa konsep, tulis persis seperti pada daftar "konsep".
- Predikat konsisten, misalnya bagian_dari, jenis_dari, adalah, memiliki, digunakan_untuk, menyebabkan,
  bergantung_pada, berbeda_dengan, terdiri_dari. Definisi memakai predikat "adalah".
- ID fakta berurutan F1, F2, dst. Keluarkan JSON saja.

MATERI:
\"\"\"
{materi}
\"\"\"
"""


def build_kb(gem: Gemini, text: str, pdf_bytes: bytes | None = None) -> KnowledgeBase:
    text = text[:MAX_CHARS]
    prompt = KB_PROMPT.format(materi=text or "(lihat dokumen PDF terlampir)")
    data = gem.generate_json(prompt, temperature=0.1, pdf_bytes=None if text.strip() else pdf_bytes)

    konsep, seen = [], set()
    for k in data.get("konsep", []):
        nama = k.get("nama")
        if nama and nama.lower() not in seen:
            seen.add(nama.lower())
            konsep.append({"nama": nama, "alias": k.get("alias") or [],
                           "definisi_ringkas": k.get("definisi_ringkas", ""), "sumber": k.get("sumber", "-")})

    fakta = []
    for f in data.get("fakta", []):
        if f.get("kalimat"):
            fakta.append({"id": f"F{len(fakta) + 1}", "kalimat": f["kalimat"],
                          "predikat": snake(f.get("predikat", "")),
                          "argumen": [str(a) for a in f.get("argumen") or []],
                          "sumber": f.get("sumber", "-")})

    if not konsep and not fakta:
        raise GeminiError("tidak ada konsep atau fakta yang bisa diekstrak dari materi")
    return KnowledgeBase(dokumen=data.get("dokumen", {}), konsep=konsep, fakta=fakta)


# ---------------------------------------------------------------- rangkuman
SUMMARY_PROMPT = """Susun rangkuman materi kuliah berikut untuk mahasiswa dalam bahasa Indonesia yang sederhana.
Pakai knowledge base dan teks materi sebagai dasar, jangan menambah informasi dari luar materi.

Format Markdown:
## Gambaran Umum
(2-3 kalimat)
## Konsep Utama
(daftar konsep dengan penjelasan singkat, nama konsep dicetak tebal)
## Hubungan Antar Konsep
(poin-poin relasi penting)
## Poin yang Perlu Diingat
(5-8 poin yang perlu diprioritaskan)

KNOWLEDGE BASE:
{kb}

TEKS MATERI:
\"\"\"
{materi}
\"\"\"
"""


def make_summary(gem: Gemini, kb: KnowledgeBase, text: str) -> str:
    return gem.generate(SUMMARY_PROMPT.format(kb=kb.to_json(), materi=text[:60_000]))


# ---------------------------------------------------------------- tanya jawab
GOAL_PROMPT = """Mahasiswa bertanya tentang sebuah materi. Tentukan konsep dan relasi yang ditanyakan.

Konsep di knowledge base: {konsep}
Riwayat percakapan: {riwayat}
Pertanyaan: "{q}"

Keluarkan JSON:
{{"konsep": ["konsep yang ditanyakan, dipetakan ke daftar konsep bila bisa"],
  "relasi": "nama relasi snake_case atau null"}}
Jika pertanyaan tidak terkait materi, isi "konsep" dengan [].
"""

ANSWER_PROMPT = """Jawab pertanyaan mahasiswa hanya berdasarkan fakta berikut. Jangan menambah informasi di luar
fakta. Jika fakta belum cukup untuk sebagian pertanyaan, katakan bagian itu tidak ada di materi.
Jawab jelas, sederhana, dan ringkas (maksimal sekitar 150 kata), langsung ke inti tanpa sapaan pembuka.
Jangan menyebut ID fakta (F1, F2, dst.) maupun nama predikat.

Pertanyaan: {q}

Fakta:
{fakta}

Definisi konsep:
{konsep}
"""


def clean_answer(text: str) -> str:
    text = re.sub(r"\s*[\(\[]\s*F\d+(?:\s*[,;&/]\s*(?:dan\s+)?F\d+)*\s*[\)\]]", "", text)
    text = re.sub(r"\s*\bF\d+\b(?=\s*[,.;)])", "", text)
    return re.sub(r"[ \t]+\n", "\n", text).strip()


def backward_chain(kb: KnowledgeBase, concepts: list[str], relation: str | None,
                   max_depth: int = 2, limit: int = 15) -> list[dict]:
    """Telusuri fakta dari konsep yang ditanyakan; kedalaman berikutnya hanya relasi struktural."""
    names = set(kb.concept_names())
    chosen: dict[str, dict] = {}
    frontier, visited = set(concepts), set()

    for depth in range(1, max_depth + 1):
        nxt = set()
        for f in kb.fakta:
            args = f["argumen"]
            if f["id"] in chosen or not any(a in frontier for a in args):
                continue
            if depth > 1 and f["predikat"] not in STRUCTURAL:
                continue
            chosen[f["id"]] = f
            nxt.update(a for a in args if a in names and a not in visited)
        visited |= frontier
        frontier = nxt - visited
        if not frontier:
            break

    goal = set(concepts)

    def score(f):
        s = 2 * len(set(f["argumen"]) & goal)
        if relation and snake(relation) == f["predikat"]:
            s += 2
        return -s

    return sorted(chosen.values(), key=score)[:limit]


@dataclass
class Answer:
    text: str
    found: bool


def answer_question(gem: Gemini, kb: KnowledgeBase, q: str, history: list[dict]) -> Answer:
    riwayat = " | ".join(f"{m['role']}: {m['content'][:120]}" for m in history[-4:]) or "-"
    goal = gem.generate_json(
        GOAL_PROMPT.format(konsep=", ".join(kb.concept_names()), riwayat=riwayat, q=q), temperature=0.0)

    concepts = []
    for c in goal.get("konsep") or []:
        found = kb.find_concept(str(c))
        if found and found not in concepts:
            concepts.append(found)

    padded = f" {normalize(q)} "
    for k in kb.konsep:
        for alt in [k["nama"], *k.get("alias", [])]:
            a = normalize(alt)
            if a and f" {a} " in padded and k["nama"] not in concepts:
                concepts.append(k["nama"])

    facts = backward_chain(kb, concepts, goal.get("relasi")) if concepts else []
    if not facts:
        return Answer(NOT_FOUND_MSG, False)

    fakta = "\n".join(f"- {f['kalimat']}" for f in facts)
    konsep = "\n".join(f"- {k['nama']}: {k['definisi_ringkas']}" for k in kb.konsep
                       if k["nama"] in concepts) or "-"
    text = gem.generate(ANSWER_PROMPT.format(q=q, fakta=fakta, konsep=konsep), temperature=0.2)
    return Answer(clean_answer(text), True)
