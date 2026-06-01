import json
import os
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

try:
    from langchain_ollama import OllamaEmbeddings
except Exception:
    from langchain_community.embeddings import OllamaEmbeddings


DATASET_PATH = Path("./data/dataset_grouped_updated.json")
CHROMA_PATH = Path("./chroma_db_toba_clean")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
COLLECTION_NAME = "toba_wisata"
BATCH_SIZE = 25


def load_dataset(path):
    with path.open("r", encoding="utf-8") as file_handle:
        return json.load(file_handle)


def unique_places(items):
    seen = set()
    result = []
    for item in items or []:
        key = (
            str(item.get("nama") or "").strip().lower(),
            str(item.get("alamat") or "").strip().lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def supporting_line(record, key, label, limit=8):
    places = unique_places((record.get("supporting_places") or {}).get(key, []))[:limit]
    if not places:
        return f"{label}: tidak ada data."

    values = []
    for place in places:
        name = place.get("nama") or "-"
        rating = place.get("rating") or 0
        if rating:
            values.append(f"{name} (rating {rating})")
        else:
            values.append(name)
    return f"{label}: " + ", ".join(values)


def build_page_content(record):
    lines = [
        f"Nama destinasi: {record.get('nama_display') or record.get('nama_wisata')}",
        f"Nama internal: {record.get('nama_wisata')}",
        f"Kategori: {record.get('kategori')}",
        f"Kabupaten: {record.get('kabupaten') or '-'}",
        f"Sub lokasi: {record.get('sub_lokasi') or '-'}",
        f"Alamat: {record.get('alamat') or '-'}",
        f"Rating: {record.get('rating') or 0}",
        f"Jumlah review: {record.get('total_reviews') or 0}",
        supporting_line(record, "restoran_halal", "Restoran halal"),
        supporting_line(record, "restoran_non_halal", "Restoran non-halal"),
        supporting_line(record, "hotel", "Hotel/Akomodasi"),
        supporting_line(record, "cafe", "Cafe"),
    ]

    reviews = [str(item).strip() for item in (record.get("reviews") or []) if str(item).strip()]
    if reviews:
        lines.append("Cuplikan review:")
        for review in reviews[:4]:
            lines.append(f"- {review}")

    return "\n".join(lines)


def build_metadata(record):
    supporting = record.get("supporting_places") or {}
    return {
        "place_id": str(record.get("place_id") or ""),
        "nama_wisata": str(record.get("nama_wisata") or ""),
        "kategori": str(record.get("kategori") or ""),
        "kabupaten": str(record.get("kabupaten") or ""),
        "sub_lokasi": str(record.get("sub_lokasi") or ""),
        "has_restoran_halal": bool(supporting.get("restoran_halal")),
        "has_hotel": bool(supporting.get("hotel")),
        "has_cafe": bool(supporting.get("cafe")),
    }


def main():
    dataset = load_dataset(DATASET_PATH)
    documents = [
        Document(
            page_content=build_page_content(record),
            metadata=build_metadata(record),
        )
        for record in dataset
    ]
    ids = [
        str(record.get("place_id") or f"wisata-{index}")
        for index, record in enumerate(dataset, start=1)
    ]

    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST)
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
        embedding_function=embeddings,
    )
    print(f"Memulai rebuild Chroma DB dari {len(documents)} dokumen...")

    for start in range(0, len(documents), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(documents))
        vector_store.add_documents(
            documents=documents[start:end],
            ids=ids[start:end],
        )
        print(f"- Indexed {end}/{len(documents)} dokumen")

    final_count = vector_store._collection.count()

    print("Selesai rebuild Chroma DB.")
    print(f"- Path: {CHROMA_PATH.resolve()}")
    print(f"- Dokumen sumber: {len(documents)}")
    print(f"- Dokumen tersimpan: {final_count}")
    print(f"- Ollama host: {OLLAMA_HOST}")
    print(f"- Embedding model: {EMBED_MODEL}")
    print(f"- Collection: {COLLECTION_NAME}")


if __name__ == "__main__":
    main()
