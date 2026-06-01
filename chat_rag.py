import argparse
import sys

from rag_engine import ANSWER_MODE, DOMAIN_REJECTION_MESSAGE, RagEngine, normalize_answer_mode


MODE_OPTIONS = {
    "1": "auto",
    "2": "llm",
    "3": "direct",
}

MODE_LABELS = {
    "auto": "LLM lalu fallback ke data RAG",
    "llm": "LLM saja",
    "direct": "Data RAG saja tanpa model generatif",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Chatbot RAG Danau Toba berbasis Chroma dan Ollama."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "llm", "direct"],
        help="Pilih mode jawaban: auto, llm, atau direct.",
    )
    parser.add_argument(
        "--no-mode-prompt",
        action="store_true",
        help="Gunakan mode dari --mode atau environment tanpa menampilkan menu pilihan.",
    )
    return parser.parse_args()


def choose_answer_mode(args):
    default_mode = normalize_answer_mode(args.mode or ANSWER_MODE)
    if args.mode or args.no_mode_prompt or not sys.stdin.isatty():
        return default_mode

    print("\nPilih mode jawaban:")
    print("1. auto   - LLM lalu fallback ke data RAG")
    print("2. llm    - LLM saja")
    print("3. direct - Data RAG saja tanpa model generatif")
    print(f"Tekan Enter untuk memakai default [{default_mode}].")

    while True:
        selected = input("Mode [1/2/3]: ").strip().lower()
        if not selected:
            return default_mode
        if selected in MODE_OPTIONS:
            return MODE_OPTIONS[selected]
        if selected in MODE_LABELS:
            return selected
        print("Pilihan tidak valid. Gunakan 1, 2, 3, auto, llm, atau direct.")


def main():
    args = parse_args()
    selected_mode = choose_answer_mode(args)

    print("-> Menginisialisasi Embedding & Menghubungkan ke Chroma DB Terstruktur...")
    try:
        engine = RagEngine(answer_mode=selected_mode)
    except Exception as error:
        print(f"\n[ERROR] Gagal menyiapkan engine RAG. Detail: {error}")
        return

    status = engine.status()

    print("\n" + "=" * 72)
    print("        SISTEM CHATBOT RAG DANAU TOBA & IT DEL (CHROMA + OLLAMA)")
    print("=" * 72)
    print("Sistem ini hanya menjawab rekomendasi destinasi wisata beserta tempat pendukung terkait.")
    print(f"Ollama host: {status['ollama_host']}")
    print(f"Collection Chroma: {status['collection_name']} | Total dokumen: {status['collection_count']}")
    print(f"Mode jawaban: {status['answer_mode']} ({MODE_LABELS[status['answer_mode']]})")
    print(f"Model embedding: {status['embed_model']}")
    if status["answer_mode"] == "direct":
        print("Model generatif: nonaktif (mode direct)")
    else:
        availability = "siap" if status["llm_available"] else "tidak tersedia"
        print(f"Model generatif: {status['gen_model']} | Status: {availability}")
    print("Ketik 'keluar' atau 'exit' untuk menyudahi percakapan.\n")

    while True:
        try:
            query = input("Anda: ")

            if query.strip().lower() in ["keluar", "exit"]:
                print("\nTerima kasih telah menggunakan Chatbot RAG. Sampai jumpa!")
                break

            if not query.strip():
                continue

            print("AI sedang mengambil dokumen wisata dari RAG dan merumuskan jawaban...", end="\r")
            result = engine.ask(query)

            if result["answer"] == DOMAIN_REJECTION_MESSAGE:
                print(f"AI: {result['answer']}\n")
                print("-" * 60)
                continue

            for line in result["debug"]:
                print(line)
            print("=" * 60)
            print(f"AI: {result['answer']}\n")
            print("-" * 60)

        except KeyboardInterrupt:
            print("\n\nSesi dihentikan secara paksa. Sampai jumpa!")
            break
        except Exception as error:
            print(f"\nTerjadi kesalahan teknis: {error}\n")


if __name__ == "__main__":
    main()
