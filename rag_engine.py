import json
import os
import re
import unicodedata
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

DATASET_PATH = Path("./data/dataset_grouped_updated.json")
CHROMA_PATH = "./chroma_db_toba_clean"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
COLLECTION_NAME = "toba_wisata"
GEN_MODEL = os.getenv("OLLAMA_GEN_MODEL", "qwen3:4b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
ANSWER_MODE = os.getenv("RAG_ANSWER_MODE", "auto")
TOP_WISATA = 3
TOP_SUPPORTING = 5
RAG_K = 12
RAG_FETCH_K = 24
SUPPORTED_ANSWER_MODES = {"auto", "llm", "direct"}

GENERIC_STOPWORDS = {
    "ada",
    "adakah",
    "agar",
    "aku",
    "apakah",
    "atau",
    "bagaimana",
    "bagus",
    "bagi",
    "berikan",
    "buat",
    "boleh",
    "cari",
    "cariin",
    "coba",
    "dalam",
    "dan",
    "dari",
    "daerah",
    "dengan",
    "di",
    "itu",
    "jadi",
    "juga",
    "kalau",
    "kami",
    "ke",
    "kira",
    "kota",
    "kuliner",
    "lokasi",
    "mau",
    "minta",
    "mohon",
    "rekomendasi",
    "rekomenasi",
    "rekomendasikan",
    "resto",
    "restoran",
    "rumah",
    "makan",
    "saja",
    "sekitar",
    "sesuai",
    "supporting",
    "tempat",
    "terdekat",
    "tersebut",
    "tolong",
    "tujuan",
    "untuk",
    "user",
    "wisata",
    "yang",
}

CATEGORY_BONUS = {
    "wisata bahari": 1.3,
    "wisata alam": 1.2,
    "wisata budaya": 0.9,
    "wisata budaya sejarah": 0.9,
    "wisata sejarah": 0.8,
    "wisata lainnya": -0.3,
    "wisata rohani": 0.2,
}

WEAK_DESTINATION_HINTS = {
    "bistro",
    "resto",
    "restaurant",
    "coffee",
    "cafe",
    "kota",
}

DOMAIN_REJECTION_MESSAGE = (
    "Maaf, pertanyaan di luar konteks sistem. Sistem ini hanya melayani rekomendasi destinasi wisata "
    "beserta tempat pendukung terkait."
)

TOURISM_CORE_KEYWORDS = {
    "wisata",
    "destinasi",
    "pantai",
    "museum",
    "air terjun",
    "bukit",
    "danau",
    "monumen",
    "makam",
    "tugu",
    "pulau",
    "geopark",
    "pemandian",
}

RECOMMENDATION_INTENT_KEYWORDS = {
    "rekomendasi",
    "rekomenasi",
    "rekomendasikan",
    "bagaimana dengan",
    "apa saja",
    "coba berikan",
    "berikan",
    "cari",
    "carikan",
    "ada",
    "yang ada",
    "yang punya",
    "beserta",
}


def safe_float(value):
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def normalize_text(text):
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    return [token for token in normalize_text(text).split() if token]


def load_dataset(path):
    with path.open("r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def build_known_locations(records):
    locations = set()
    for item in records:
        for field in ("kabupaten", "sub_lokasi"):
            value = normalize_text(item.get(field))
            if len(value) >= 3:
                locations.add(value)
    return sorted(locations, key=len, reverse=True)


def build_record_indexes(records):
    by_place_id = {}
    by_name = {}
    for record in records:
        place_id = str(record.get("place_id") or "").strip()
        if place_id:
            by_place_id[place_id] = record

        names = {
            normalize_text(record.get("nama_wisata")),
            normalize_text(record.get("nama_display")),
        }
        for name in names:
            if name:
                by_name[name] = record
    return by_place_id, by_name


def is_supported_query(query, known_locations):
    query_norm = normalize_text(query)
    has_tourism_core = any(keyword in query_norm for keyword in TOURISM_CORE_KEYWORDS)
    has_intent = any(keyword in query_norm for keyword in RECOMMENDATION_INTENT_KEYWORDS)
    has_location = any(location in query_norm for location in known_locations)
    return has_tourism_core and (has_intent or has_location)


def extract_constraints(query, known_locations):
    query_norm = normalize_text(query)
    requested_locations = []
    for location in known_locations:
        if location and location in query_norm:
            requested_locations.append(location)

    requested_locations = list(dict.fromkeys(requested_locations))
    query_tokens = [
        token
        for token in tokenize(query)
        if token not in GENERIC_STOPWORDS and token not in requested_locations
    ]

    wants_halal = any(keyword in query_norm for keyword in ("halal", "muslim"))
    wants_restaurant = any(
        keyword in query_norm
        for keyword in ("restoran", "rumah makan", "kuliner", "makan", "halal", "muslim")
    )
    wants_hotel = any(
        keyword in query_norm
        for keyword in ("hotel", "homestay", "penginapan", "akomodasi")
    )

    if wants_restaurant:
        requested_supporting = ["restoran_halal"] if wants_halal else ["restoran_halal", "restoran_non_halal"]
    elif wants_hotel:
        requested_supporting = ["hotel"]
    else:
        requested_supporting = ["restoran_halal", "hotel"]

    return {
        "query_norm": query_norm,
        "query_tokens": query_tokens,
        "requested_locations": requested_locations,
        "wants_halal": wants_halal,
        "requested_supporting": requested_supporting,
    }


def build_record_text(record):
    return normalize_text(
        " ".join(
            str(record.get(field, ""))
            for field in ("nama_wisata", "nama_display", "kategori", "sub_lokasi", "kabupaten", "alamat")
        )
    )


def score_location_match(sub_lokasi, kabupaten, alamat, requested_locations):
    if not requested_locations:
        return 0.0

    sub_lokasi_norm = normalize_text(sub_lokasi)
    kabupaten_norm = normalize_text(kabupaten)
    alamat_norm = normalize_text(alamat)
    score = 0.0

    for location in requested_locations:
        if not location:
            continue
        if location in sub_lokasi_norm:
            score += 2.5
            continue
        if location in kabupaten_norm:
            score += 2.0
            continue
        if f"kec {location}" in alamat_norm:
            score += 1.5
            continue
        if f"kabupaten {location}" in alamat_norm:
            score += 1.5
            continue

    return score


def score_keyword_overlap(text, query_tokens):
    if not query_tokens:
        return 0.0
    return sum(1 for token in query_tokens if token in text)


def score_record(record, constraints, rag_rank=0):
    record_text = build_record_text(record)
    location_score = score_location_match(
        record.get("sub_lokasi"),
        record.get("kabupaten"),
        record.get("alamat"),
        constraints["requested_locations"],
    )

    if constraints["requested_locations"] and location_score == 0:
        return None

    supporting_places = record.get("supporting_places", {})
    if "restoran_halal" in constraints["requested_supporting"] and not supporting_places.get("restoran_halal"):
        return None
    if "hotel" in constraints["requested_supporting"] and not supporting_places.get("hotel"):
        return None

    name_norm = normalize_text(record.get("nama_wisata"))
    category_norm = normalize_text(record.get("kategori"))
    query_norm = constraints["query_norm"]

    score = 0.0
    score += max(0.0, 4.0 - rag_rank)
    score += location_score * 4.0
    score += score_keyword_overlap(record_text, constraints["query_tokens"]) * 2.0
    score += CATEGORY_BONUS.get(category_norm, 0.0)
    score += safe_float(record.get("rating")) / 2.0
    score += min(safe_float(record.get("total_reviews")) / 100.0, 2.0)

    if name_norm and name_norm in query_norm:
        score += 8.0

    if category_norm == "wisata lainnya" and any(hint in name_norm for hint in WEAK_DESTINATION_HINTS):
        score -= 4.0

    return score


def rank_supporting_places(record, supporting_key, constraints, max_items=TOP_SUPPORTING):
    places = record.get("supporting_places", {}).get(supporting_key, [])
    if not places:
        return []

    requested_locations = constraints["requested_locations"]
    parent_sub_lokasi = normalize_text(record.get("sub_lokasi"))
    parent_kabupaten = normalize_text(record.get("kabupaten"))
    seen = set()
    ranked = []

    for place in places:
        name_norm = normalize_text(place.get("nama"))
        if not name_norm or name_norm in seen:
            continue
        seen.add(name_norm)

        place_text = normalize_text(
            " ".join(
                str(place.get(field, ""))
                for field in ("nama", "sub_lokasi", "alamat", "kategori")
            )
        )

        location_score = score_location_match(
            place.get("sub_lokasi"),
            "",
            place.get("alamat"),
            requested_locations,
        )
        same_sub_lokasi = 1 if parent_sub_lokasi and parent_sub_lokasi in place_text else 0
        same_kabupaten = 1 if parent_kabupaten and parent_kabupaten in place_text else 0

        if requested_locations and location_score == 0 and same_sub_lokasi == 0 and same_kabupaten == 0:
            continue

        score = 0.0
        score += location_score * 4.0
        score += same_sub_lokasi * 3.0
        score += same_kabupaten * 1.0
        score += safe_float(place.get("rating")) / 5.0

        ranked.append((score, safe_float(place.get("rating")), place))

    if not ranked:
        for place in places:
            ranked.append((safe_float(place.get("rating")) / 5.0, safe_float(place.get("rating")), place))

    ranked.sort(
        key=lambda item: (
            -item[0],
            -item[1],
            normalize_text(item[2].get("nama")),
        )
    )

    return [place for _, _, place in ranked[:max_items]]


def format_supporting_list(record, supporting_key, constraints):
    label_map = {
        "hotel": "Hotel/Akomodasi",
        "restoran_halal": "Restoran halal",
        "restoran_non_halal": "Restoran non-halal",
    }

    places = rank_supporting_places(record, supporting_key, constraints)
    if not places:
        return f"{label_map[supporting_key]}: tidak ada data yang cocok."

    names = []
    for place in places:
        rating = safe_float(place.get("rating"))
        if rating > 0:
            names.append(f"{place.get('nama')} (rating {rating:.1f})")
        else:
            names.append(str(place.get("nama")))

    return f"{label_map[supporting_key]}: " + ", ".join(names)


def build_structured_answer(records, constraints):
    if not records:
        return "Maaf, data yang sesuai tidak tersedia dalam pusat informasi kami."

    if constraints["requested_locations"]:
        area_label = ", ".join(constraints["requested_locations"])
    else:
        area_label = "lokasi yang diminta"

    lines = [
        f"Berikut rekomendasi tempat wisata di {area_label} berdasarkan data terstruktur yang tersedia:",
        "",
    ]

    for index, record in enumerate(records, start=1):
        rating = safe_float(record.get("rating"))
        rating_text = f"{rating:.1f}" if rating > 0 else "tidak tersedia"

        lines.append(f"{index}. {record.get('nama_display') or record.get('nama_wisata')}")
        lines.append(f"   Kategori: {record.get('kategori')} | Rating: {rating_text}")
        lines.append(f"   Lokasi: {record.get('alamat')}")

        for supporting_key in constraints["requested_supporting"]:
            lines.append(f"   {format_supporting_list(record, supporting_key, constraints)}")

        lines.append("")

    if constraints["wants_halal"]:
        lines.append(
            "Catatan: daftar restoran halal di atas difilter dari supporting_places pada area yang sama. "
            "Karena data belum memiliki koordinat/jarak, hasil ini merepresentasikan area terdekat menurut lokasi teks, "
            "bukan estimasi jarak tempuh aktual."
        )

    return "\n".join(lines).strip()


def build_llm_context(records, constraints):
    blocks = []
    for index, record in enumerate(records, start=1):
        rating = safe_float(record.get("rating"))
        rating_text = f"{rating:.1f}" if rating > 0 else "tidak tersedia"
        lines = [
            f"{index}. Nama: {record.get('nama_display') or record.get('nama_wisata')}",
            f"   Kategori: {record.get('kategori')}",
            f"   Rating: {rating_text}",
            f"   Lokasi: {record.get('alamat') or '-'}",
        ]
        for supporting_key in constraints["requested_supporting"]:
            lines.append(f"   {format_supporting_list(record, supporting_key, constraints)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def preprocess_query(query):
    q_lower = query.lower()
    suffix = ["Tempat Wisata", "Destinasi Wisata", "Danau Toba"]
    if "halal" in q_lower or "muslim" in q_lower:
        suffix.append("Restoran Halal")
    if "hotel" in q_lower or "penginapan" in q_lower or "akomodasi" in q_lower:
        suffix.append("Hotel Akomodasi")
    return query + " " + " ".join(suffix)


def normalize_answer_mode(value):
    mode = str(value or "").strip().lower()
    return mode if mode in SUPPORTED_ANSWER_MODES else "auto"


class RagEngine:
    def __init__(
        self,
        dataset_path=DATASET_PATH,
        chroma_path=CHROMA_PATH,
        ollama_host=OLLAMA_HOST,
        gen_model=GEN_MODEL,
        embed_model=EMBED_MODEL,
        answer_mode=ANSWER_MODE,
        collection_name=COLLECTION_NAME,
    ):
        self.dataset_path = Path(dataset_path)
        self.chroma_path = chroma_path
        self.ollama_host = ollama_host
        self.gen_model = gen_model
        self.embed_model = embed_model
        self.answer_mode = normalize_answer_mode(answer_mode)
        self.collection_name = collection_name

        self.dataset = load_dataset(self.dataset_path)
        self.known_locations = build_known_locations(self.dataset)
        self.by_place_id, self.by_name = build_record_indexes(self.dataset)
        self.retriever, self.collection_count = self._initialize_vector_store()
        self.llm = self._initialize_llm()

    def _initialize_models(self):
        try:
            from langchain_ollama import OllamaEmbeddings, OllamaLLM
        except Exception:
            from langchain_community.embeddings import OllamaEmbeddings
            from langchain_community.llms import Ollama as OllamaLLM
        return OllamaEmbeddings, OllamaLLM

    def _initialize_vector_store(self):
        from langchain_chroma import Chroma

        OllamaEmbeddings, _ = self._initialize_models()
        embeddings = OllamaEmbeddings(model=self.embed_model, base_url=self.ollama_host)
        vector_store = Chroma(
            collection_name=self.collection_name,
            persist_directory=self.chroma_path,
            embedding_function=embeddings,
        )
        collection_count = vector_store._collection.count()
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": RAG_K, "fetch_k": RAG_FETCH_K},
        )
        return retriever, collection_count

    def _initialize_llm(self):
        if self.answer_mode == "direct":
            return None

        _, OllamaLLM = self._initialize_models()
        try:
            return OllamaLLM(model=self.gen_model, base_url=self.ollama_host)
        except Exception:
            return None

    def status(self):
        return {
            "ollama_host": self.ollama_host,
            "collection_name": self.collection_name,
            "collection_count": self.collection_count,
            "gen_model": self.gen_model,
            "embed_model": self.embed_model,
            "answer_mode": self.answer_mode,
            "llm_available": self.llm is not None,
        }

    def _infer_record_from_doc(self, doc):
        metadata = getattr(doc, "metadata", {}) or {}
        place_id = str(metadata.get("place_id") or "").strip()
        if place_id and place_id in self.by_place_id:
            return self.by_place_id[place_id]

        first_line = ""
        content = getattr(doc, "page_content", "") or ""
        if content:
            first_line = content.splitlines()[0]

        first_line_norm = normalize_text(first_line)
        if first_line_norm.startswith("nama destinasi"):
            first_line_norm = normalize_text(first_line_norm.replace("nama destinasi", "", 1))

        if first_line_norm in self.by_name:
            return self.by_name[first_line_norm]

        for key, record in self.by_name.items():
            if key and key in first_line_norm:
                return record

        return None

    def _rag_search(self, query, constraints):
        optimized_query = preprocess_query(query)
        docs = self.retriever.invoke(optimized_query)

        seen = set()
        scored_records = []
        for rag_rank, doc in enumerate(docs):
            record = self._infer_record_from_doc(doc)
            if record is None:
                continue

            record_key = (normalize_text(record.get("nama_wisata")), normalize_text(record.get("alamat")))
            if record_key in seen:
                continue
            seen.add(record_key)

            score = score_record(record, constraints, rag_rank=rag_rank)
            if score is None:
                continue

            scored_records.append((score, safe_float(record.get("rating")), record, doc))

        scored_records.sort(
            key=lambda item: (
                -item[0],
                -item[1],
                normalize_text(item[2].get("nama_wisata")),
            )
        )

        selected_records = [item[2] for item in scored_records[:TOP_WISATA]]
        selected_docs = [item[3] for item in scored_records[:TOP_WISATA]]
        return selected_records, selected_docs

    def _generate_llm_answer(self, query, records, constraints, debug_lines):
        if self.llm is None or not records:
            debug_lines.append("[DEBUG LLM] LLM tidak tersedia atau tidak ada record terpilih.")
            return None

        if constraints["requested_locations"]:
            area_label = ", ".join(constraints["requested_locations"])
        else:
            area_label = "lokasi yang diminta"

        context = build_llm_context(records, constraints)
        note_line = ""
        if constraints["wants_halal"]:
            note_line = (
                "Tambahkan satu catatan singkat bahwa daftar restoran halal didasarkan pada supporting_places di area yang sama "
                "dan belum berbasis koordinat/jarak aktual."
            )

        prompt = f"""Anda adalah asisten rekomendasi wisata Danau Toba.

Tugas:
- Jawab HANYA berdasarkan konteks data yang diberikan.
- Jangan menambah destinasi, restoran, hotel, atau fakta lain di luar konteks.
- Pertahankan format rapi dalam bahasa Indonesia.
- Berikan 3 rekomendasi yang paling relevan dari konteks.
- Fokus pada permintaan pengguna: "{query}"
- Area tujuan: {area_label}
- Jika pengguna meminta restoran, tampilkan restoran yang tersedia dari konteks.
- Jika pengguna meminta hotel, tampilkan hotel yang tersedia dari konteks.
- Jangan menyebut proses retrieval, embedding, Chroma, atau istilah teknis lain.
- Jangan gunakan markdown table.
- Jangan gunakan informasi di luar konteks.
- {note_line if note_line else "Tidak perlu menambahkan catatan khusus bila tidak diminta."}

Format jawaban:
Berikut rekomendasi tempat wisata di <area> berdasarkan data terstruktur yang tersedia:

1. <nama>
   Kategori: <kategori> | Rating: <rating>
   Lokasi: <alamat>
   <supporting place sesuai konteks>

Konteks data:
{context}
"""

        try:
            debug_lines.append(
                f"[DEBUG LLM] Mengirim {len(records)} kandidat ke model {self.gen_model} "
                f"melalui {self.ollama_host}..."
            )
            response = self.llm.invoke(prompt)
        except Exception as error:
            debug_lines.append(f"[DEBUG LLM] Gagal memanggil model {self.gen_model}: {error}")
            return None

        if isinstance(response, str):
            answer = response.strip()
        else:
            answer = str(response).strip()

        if answer:
            debug_lines.append(f"[DEBUG LLM] Respons berhasil diterima dari model {self.gen_model}.")
        else:
            debug_lines.append(f"[DEBUG LLM] Model {self.gen_model} mengembalikan respons kosong.")

        return answer or None

    def ask(self, query):
        debug_lines = []

        if self.collection_count == 0:
            raise RuntimeError(
                f"Chroma DB kosong. Jalankan rebuild index terlebih dahulu ke collection '{self.collection_name}'."
            )

        if not query or not query.strip():
            return {
                "ok": False,
                "answer": "",
                "debug": debug_lines,
                "used_llm": False,
                "used_fallback": False,
                "candidates": [],
            }

        if not is_supported_query(query, self.known_locations):
            return {
                "ok": True,
                "answer": DOMAIN_REJECTION_MESSAGE,
                "debug": debug_lines,
                "used_llm": False,
                "used_fallback": False,
                "candidates": [],
            }

        constraints = extract_constraints(query, self.known_locations)
        selected_records, selected_docs = self._rag_search(query, constraints)

        debug_lines.append(f"[DEBUG RAG] Menarik {len(selected_docs)} dokumen kandidat dari Chroma:")
        candidate_names = []
        for index, doc in enumerate(selected_docs, start=1):
            first_line = (doc.page_content or "").split("\n")[0]
            debug_lines.append(f"  {index}. {first_line}")
            candidate_names.append(first_line.replace("Nama destinasi:", "").strip())

        answer = None
        used_llm = False
        used_fallback = False

        if self.answer_mode == "direct":
            debug_lines.append("[DEBUG MODE] Mode jawaban 'direct' aktif. Melewati model generatif.")
            answer = build_structured_answer(selected_records, constraints)
        elif self.answer_mode == "llm":
            debug_lines.append("[DEBUG MODE] Mode jawaban 'llm' aktif. Hanya menggunakan model generatif.")
            answer = self._generate_llm_answer(query, selected_records, constraints, debug_lines)
            used_llm = bool(answer)
            if answer:
                debug_lines.append("[DEBUG LLM] Jawaban akhir menggunakan output model.")
            else:
                answer = (
                    "Maaf, mode jawaban LLM aktif tetapi model generatif tidak tersedia atau gagal merespons. "
                    "Gunakan `RAG_ANSWER_MODE=auto` atau `RAG_ANSWER_MODE=direct` untuk tetap mendapatkan "
                    "jawaban dari data RAG."
                )
        else:
            debug_lines.append("[DEBUG MODE] Mode jawaban 'auto' aktif. Prioritas ke model generatif, lalu fallback ke data RAG.")
            answer = self._generate_llm_answer(query, selected_records, constraints, debug_lines)
            used_llm = bool(answer)

            if not answer:
                debug_lines.append("[DEBUG LLM] Menggunakan fallback template statis.")
                answer = build_structured_answer(selected_records, constraints)
                used_fallback = True
            else:
                debug_lines.append("[DEBUG LLM] Jawaban akhir menggunakan output model.")

        return {
            "ok": True,
            "answer": answer,
            "debug": debug_lines,
            "used_llm": used_llm,
            "used_fallback": used_fallback,
            "candidates": candidate_names,
            "constraints": constraints,
        }
