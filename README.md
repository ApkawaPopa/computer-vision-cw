# Underwater Image Enhancement Project

Проект для улучшения качества подводных изображений с использованием современных алгоритмов обработки изображений и метрик оценки качества.

## Структура проекта

```
project/
├── enhancement_worker.py      # Основной воркер для пакетной обработки
├── underwater_image_enhancer.py # Класс для улучшения подводных изображений
├── metrics_calculation.py     # Расчет метрик качества изображений
├── resources/
│   ├── uieb/                  # Директория для датасета UIEB
│   │   ├── raw/               # Исходные изображения
│   │   ├── reference/         # Референсные изображения
│   │   └── output/            # Улучшенные изображения
│   ├── images/                # Пользовательские изображения для тестирования
│   ├── results/
│   │   └── mine/              # Результаты улучшения пользовательских изображений
│   └── visual_reports/        # Визуальные отчеты
├── image_quality_metrics.csv  # Таблица с метриками качества
└── metrics_changes_summary.csv # Сводка изменений метрик
```

## Установка зависимостей

```bash
pip install opencv-python pandas scikit-image matplotlib numpy
```

## Подготовка датасета UIEB

Для запуска пакетной обработки необходимо скачать датасет UIEB (Underwater Image Enhancement Benchmark):

1. Скачайте датасет UIEB с официального источника
2. Создайте следующую структуру папок в директории `resources`:

```
resources/
└── uieb/
    ├── raw/           # Исходные подводные изображения
    ├── reference/     # Референсные (ручной коррекции) изображения
    └── output/        # Будут сохранены улучшенные изображения
```

3. Разместите исходные изображения в `raw/`, а соответствующие референсные изображения в `reference/` с одинаковыми именами файлов.

## Запуск пакетной обработки

Для обработки всего датасета UIEB выполните:

```bash
python enhancement_worker.py
```

Скрипт:
- Обработает все изображения в папке `resources/uieb/raw/`
- Сохранит улучшенные изображения в `resources/uieb/output/`
- Рассчитает метрики качества (PSNR, SSIM, UIQM, UCIQE)
- Создаст CSV-файлы с результатами

## Тестирование на пользовательских изображениях

### Быстрый тест на одном изображении

Создайте файл `test_enhancement.py`:

```python
import cv2
import matplotlib.pyplot as plt
from underwater_image_enhancer import UnderwaterImageEnhancer

def test_single_image(image_path, output_path):
    # Инициализация улучшителя
    enhancer = UnderwaterImageEnhancer()
    
    # Загрузка изображения
    original_img = cv2.imread(image_path)
    if original_img is None:
        print(f"Ошибка: не удалось загрузить изображение {image_path}")
        return
    
    # Улучшение изображения
    enhanced_img = enhancer.enhance_image(original_img)
    
    # Сохранение результата
    cv2.imwrite(output_path, enhanced_img)
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Оригинальное изображение (конвертация BGR -> RGB)
    original_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    axes[0].imshow(original_rgb)
    axes[0].set_title('Оригинальное изображение')
    axes[0].axis('off')
    
    # Улучшенное изображение
    enhanced_rgb = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB)
    axes[1].imshow(enhanced_rgb)
    axes[1].set_title('Улучшенное изображение')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Улучшенное изображение сохранено: {output_path}")

# Пример использования
if __name__ == "__main__":
    input_image = "resources/images/your_image.jpg"  # Укажите путь к вашему изображению
    output_image = "resources/results/mine/enhanced_result.jpg"
    test_single_image(input_image, output_image)
```

### Интерактивное тестирование с метриками

```python
import cv2
import matplotlib.pyplot as plt
from underwater_image_enhancer import UnderwaterImageEnhancer
from metrics_calculation import nmetrics

def interactive_test(image_path):
    enhancer = UnderwaterImageEnhancer()
    
    # Загрузка и преобразование изображения
    original_bgr = cv2.imread(image_path)
    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    
    # Улучшение
    enhanced_bgr = enhancer.enhance_image(original_bgr)
    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
    
    # Расчет метрик
    uiqm_orig, uciqe_orig = nmetrics(original_rgb)
    uiqm_enh, uciqe_enh = nmetrics(enhanced_rgb)
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    
    axes[0].imshow(original_rgb)
    axes[0].set_title(f'Оригинал\nUIQM: {uiqm_orig:.3f}, UCIQE: {uciqe_orig:.3f}')
    axes[0].axis('off')
    
    axes[1].imshow(enhanced_rgb)
    axes[1].set_title(f'Улучшенное\nUIQM: {uiqm_enh:.3f}, UCIQE: {uciqe_enh:.3f}')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"UIQM: {uiqm_orig:.3f} → {uiqm_enh:.3f} (Δ: {uiqm_enh-uiqm_orig:+.3f})")
    print(f"UCIQE: {uciqe_orig:.3f} → {uciqe_enh:.3f} (Δ: {uciqe_enh-uciqe_orig:+.3f})")

# Запуск теста
interactive_test("path/to/your/underwater_image.jpg")
```

## Метрики качества

Проект использует следующие метрики для оценки качества:

- **PSNR (Peak Signal-to-Noise Ratio)**: Метрика схожести с референсом
- **SSIM (Structural Similarity)**: Структурная схожесть с референсом  
- **UIQM (Underwater Image Quality Measure)**: Безреференсная метрика для подводных изображений
- **UCIQE (Underwater Color Image Quality Evaluation)**: Метрика цветового качества

## Особенности реализации

### Алгоритм улучшения включает:

1. **Баланс белого** с компенсацией красного и синего каналов
2. **CLAHE** для улучшения контраста
3. **Гамма-коррекцию** с различными параметрами
4. **Повышение резкости** через разностный метод
5. **Слияние изображений** с использованием весовых карт:
   - Лапласиан контраста
   - Салненси (выделенность)
   - Насыщенность

### Параллельная обработка

Для ускорения обработки больших датасетов используется `ProcessPoolExecutor` с настраиваемым количеством воркеров.

## Анализ результатов

После обработки создается Jupyter ноутбук для визуального анализа:
- Топ-5 изображений по различным метрикам
- Сравнение оригинальных, улучшенных и референсных изображений
- Статистика улучшений по всем метрикам

## Примечания

- Для достижения наилучших результатов рекомендуется использовать изображения в формате PNG
- Алгоритм оптимизирован для типичных проблем подводных изображений: голубой оттенок, низкая контрастность, затуманенность
- При обработке пользовательских изображений создавайте необходимые директории заранее