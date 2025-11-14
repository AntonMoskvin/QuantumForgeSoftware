# build_index.py
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
import os
import pickle

KB_DIR = "knowledge_base"
INDEX_DIR = "index"
os.makedirs(INDEX_DIR, exist_ok=True)

print("📚 Загружаю документы из knowledge_base/...")
documents = []
for file in os.listdir(KB_DIR):
    if file.endswith(".txt"):
        loader = TextLoader(os.path.join(KB_DIR, file), encoding="utf-8")
        docs = loader.load()
        # Добавляем метаданные: исходное имя файла → название сущности
        for doc in docs:
            doc.metadata["source"] = file.replace(".txt", "").replace("_", " ").title()
        documents.extend(docs)

if not documents:
    print("❌ Ошибка: в папке knowledge_base/ нет .txt файлов.")
    exit(1)

print(f"✅ Загружено {len(documents)} документов.")

print("✂️ Разбиваю на чанки...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=250,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = text_splitter.split_documents(documents)
print(f"✅ Получено {len(chunks)} чанков.")

if not chunks:
    print("❌ Ошибка: не удалось разбить документы на чанки.")
    exit(1)

print("🧠 Загружаю модель эмбеддингов...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print("📊 Создаю векторный индекс (FAISS)...")
vectorstore = FAISS.from_documents(chunks, embeddings)

# Сохраняем индекс
vectorstore.save_local(folder_path=INDEX_DIR, index_name="faiss_index")
print(f"✅ Индекс сохранён: {INDEX_DIR}/faiss_index.faiss")

# Сохраняем чанки для отладки
with open(os.path.join(INDEX_DIR, "docs.pkl"), "wb") as f:
    pickle.dump(chunks, f)
print("✅ Чанки сохранены.")

print("\n🎉 Векторный индекс успешно создан!")