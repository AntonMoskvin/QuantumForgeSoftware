# rag_bot.py
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import os

# Пути
INDEX_DIR = "index"
EMBEDDINGS_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"

# Подавление предупреждений
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# === 1. Загрузка векторного индекса ===
print("🔍 Загружаю векторный индекс...")
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL_NAME)
vectorstore = FAISS.load_local(
    folder_path=INDEX_DIR,
    embeddings=embeddings,
    index_name="faiss_index",
    allow_dangerous_deserialization=True
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# === 2. Локальная модель LLM ===
print("🤖 Загружаю локальную LLM-модель (flan-t5-base)...")
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)

pipe = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=250,
    temperature=0.4,
    top_p=0.9,
    do_sample=True,
    truncation=True
)

llm = HuggingFacePipeline(pipeline=pipe)

# === 3. Проверка релевантности через косинусное сходство ===
def is_relevant(question: str, context: str, threshold: float = 0.35) -> bool:
    """
    Проверяет, насколько контекст релевантен вопросу.
    Если схожесть ниже порога — считается нерелевантным.
    """
    from sentence_transformers import util
    try:
        q_emb = embeddings.embed_query(question)
        c_emb = embeddings.embed_query(context[:1000])  # Ограничиваем длину
        similarity = util.cos_sim(q_emb, c_emb).item()
        return similarity >= threshold
    except Exception as e:
        print(f"⚠️ Ошибка при проверке релевантности: {e}")
        return False

# === 4. Генерация ответа с фильтрацией ===
def generate_response(query: str):
    # Получаем релевантные документы
    docs = retriever.get_relevant_documents(query)

    if not docs:
        return "Я не знаю.", []

    # Фильтруем только действительно релевантные чанки
    relevant_docs = []
    for doc in docs:
        if is_relevant(query, doc.page_content):
            relevant_docs.append(doc)

    if not relevant_docs:
        return "Я не знаю.", []

    # Объединяем релевантный контекст
    context_str = "\n\n".join([doc.page_content for doc in relevant_docs])

    # Кастомный промпт с Chain-of-Thought
    prompt = f"""
Ты — корпоративный помощник QuantumForge. Отвечай только на основе предоставленного контекста.
Перед ответом размышляй шаг за шагом. Не выдумывай. Если не знаешь — скажи: "Я не знаю".

Контекст:
{context_str}

Вопрос: {query}
Ответ:
"""

    try:
        answer = llm.invoke(prompt).strip()
        # Защита от пустого или бессмысленного ответа
        if not answer or len(answer.strip()) < 5:
            answer = "Я не знаю."
    except Exception as e:
        print(f"❌ Ошибка генерации: {e}")
        answer = "Я не знаю."

    sources = [doc.metadata["source"] for doc in relevant_docs]
    return answer, sources

# === 5. Консольный интерфейс (REPL) ===
def run_bot():
    print("\n🤖 RAG-бот QuantumForge запущен!")
    print("Введите 'exit' для выхода.\n")

    while True:
        query = input("Ваш вопрос: ").strip()
        if query.lower() in ["exit", "quit"]:
            print("👋 До свидания!")
            break
        if not query:
            continue

        answer, sources = generate_response(query)

        print(f"\n💬 Ответ: {answer}")

        if sources:
            print(f"📄 Источники: {sources}")
        else:
            print("❌ Источники не найдены.")

        print("-" * 50)

if __name__ == "__main__":
    run_bot()