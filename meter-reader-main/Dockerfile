FROM python:3.10-slim

# Системные зависимости для OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Копируем зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем весь проект (app.py, твои скрипты, папку models)
COPY . .

# Проверяем, что папка с моделями на месте
RUN ls -R models/

# Запускаем сервер
CMD ["python", "app.py"]