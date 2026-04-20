import os
import cv2
import uuid
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
from draw_regions import detect_digit_boxes
from meter_reading import MeterReader

# Настройка логов, чтобы видеть процесс в Docker
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("API")

app = FastAPI(title="Meter AI Service")

# Инициализируем модель один раз при запуске сервера
try:
    reader = MeterReader(model_type="class100-0180")
    logger.info("Модель загружена успешно")
except Exception as e:
    logger.error(f"Ошибка загрузки модели: {e}")
    raise

@app.post("/recognize")
async def recognize(file: UploadFile = File(...)):
    # Генерируем временный путь
    temp_name = f"upload_{uuid.uuid4()}.jpg"
    
    try:
        # Сохраняем фото
        content = await file.read()
        with open(temp_name, "wb") as f:
            f.write(content)

        # Читаем картинку
        image = cv2.imread(temp_name)
        if image is None:
            raise HTTPException(status_code=400, detail="Не удалось прочитать изображение")

        # 1. Поиск регионов (твоя функция из draw_regions.py)
        boxes = detect_digit_boxes(image)
        if not boxes:
            return {"status": "error", "message": "Цифры не найдены на фото"}

        # 2. Распознавание (наш новый метод в MeterReader)
        result = reader.process_with_boxes(image, boxes)

        return {
            "status": "success",
            "data": {
                "text": result["value"],
                "conf": f"{result['confidence']:.2%}"
            }
        }

    except Exception as e:
        logger.error(f"Ошибка при обработке: {e}")
        return {"status": "error", "message": str(e)}

    finally:
        # ОЧИСТКА: Удаляем временный файл
        if os.path.exists(temp_name):
            os.remove(temp_name)
        # regions.json и прочее твой код создаст только если запустить main()
        # а так как мы вызываем функции напрямую, мусора не будет.

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)