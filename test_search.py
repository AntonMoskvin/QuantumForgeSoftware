# test_search.py
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

INDEX_DIR = "index"

print("🔍 Загружаю векторный индекс...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(
    folder_path=INDEX_DIR,
    embeddings=embeddings,
    index_name="faiss_index",
    allow_dangerous_deserialization=True
)

# === Тестовые запросы ===
queries = [
    "Who is Xarn Velgor?",
    "What is the Void Core?",
    "Where is Kael Dravik from?"
]

for i, query in enumerate(queries, 1):
    print(f"\n--- Запрос {i}: '{query}' ---")
    results = vectorstore.similarity_search(query, k=1)
    if results:
        doc = results[0]
        print(f"📄 Источник: {doc.metadata['source']}")
        print(f"💬 Найденный чанк: {doc.page_content.strip()}")
    else:
        print("❌ Ничего не найдено.")