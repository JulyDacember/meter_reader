import cv2
import json
import os
import argparse
import numpy as np


def detect_digit_boxes(image):
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Смягчаем размытие и увеличиваем чувствительность порога
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 21, 4)

    # Морфология для объединения цифр в один блок дисплея
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    display_box = None
    max_area = 0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        aspect_ratio = w / float(h)

        # МИНИМАЛЬНЫЕ ФИЛЬТРЫ:
        # 1. Ширина больше высоты (экран всегда вытянут)
        # 2. Площадь не совсем крошечная (больше 1% изображения)
        # 3. Убираем только экстремально узкие или высокие объекты
        if 1.5 < aspect_ratio < 7.0 and area > (width * height * 0.01):
            # Если объект в средней половине экрана по высоте (убираем края)
            if 0.15 * height < y < 0.85 * height:
                if area > max_area:
                    max_area = area
                    display_box = (x, y, w, h)

    if display_box:
        bx, by, bw, bh = display_box
        # Пытаемся определить количество цифр по ширине (7 или 8)
        num_digits = 8 if (bw / float(bh)) > 4.2 else 7
        digit_w = bw / num_digits
        boxes = []
        for i in range(num_digits):
            x1 = int(bx + (i * digit_w) + (digit_w * 0.05))
            y1 = int(by + (bh * 0.1))
            x2 = int(bx + ((i + 1) * digit_w) - (digit_w * 0.05))
            y2 = int(by + (bh * 0.9))
            boxes.append([x1, y1, x2, y2])
        return boxes

    return []

def draw_boxes(image, boxes):
    img = image.copy()
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return img


def parse_arguments():
    parser = argparse.ArgumentParser(description="Auto detect digit regions")
    parser.add_argument("image_path", help="Path to input image")
    parser.add_argument("-o", "--output", default="regions.json")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def main():
    args = parse_arguments()

    if not os.path.exists(args.image_path):
        print("Image not found")
        return

    image = cv2.imread(args.image_path)

    boxes = detect_digit_boxes(image)

    if not boxes:
        print("❌ No regions detected")
        return

    # сохраняем как раньше
    with open(args.output, "w") as f:
        json.dump(boxes, f)

    print(f"✅ Detected {len(boxes)} regions")
    print(f"Saved to {args.output}")

    # debug визуализация
    if args.debug:
        debug_img = draw_boxes(image, boxes)
        cv2.imshow("Detected Regions", debug_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()