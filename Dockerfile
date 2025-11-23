# Dockerfile
FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Установка зависимостей
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем нужные файлы
COPY knowledge_base/ ./knowledge_base/
COPY index/ ./index/
COPY test_search.py .
COPY rag_bot.py .

#CMD ["python", "test_search.py"]

CMD ["python", "rag_bot.py"]
