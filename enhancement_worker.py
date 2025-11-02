import os
import cv2
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from underwater_image_enhancer import UnderwaterImageEnhancer
from metrics_calculation import rmetrics, nmetrics


def enhance_image_io(input_path, output_path):
    """
    Основная функция для улучшения изображения
    """
    # Загрузка изображения
    image = cv2.imread(input_path)
    if image is None:
        print(f"Ошибка: не удалось загрузить изображение {input_path}")
        return None

    # Обработка изображения
    enhanced = enhancer.enhance_image(image)

    # Сохранение результата
    cv2.imwrite(output_path, enhanced)

    return enhanced


def process_single_image(filename):
    """
    Функция для обработки одного изображения с референсом
    """
    directory_raw = 'resources/uieb/raw'
    directory_out = 'resources/uieb/output'
    directory_ref = 'resources/uieb/reference'

    filepath = os.path.join(directory_raw, filename)
    input_image_path = filepath
    output_image_path = os.path.join(directory_out, filename)
    reference_image_path = os.path.join(directory_ref, filename)

    # Создаем экземпляр enhancer для каждого процесса
    local_enhancer = UnderwaterImageEnhancer()

    # Загрузка изображений
    original = cv2.cvtColor(cv2.imread(input_image_path), cv2.COLOR_BGR2RGB)
    reference = cv2.cvtColor(cv2.imread(reference_image_path), cv2.COLOR_BGR2RGB)

    # Обработка изображения с локальным enhancer
    image = cv2.imread(input_image_path)
    enhanced_image = local_enhancer.enhance_image(image)
    cv2.imwrite(output_image_path, enhanced_image)
    enhanced = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2RGB)

    # Вычисление метрик
    psnr_orig, ssim_orig = rmetrics(original, reference)
    psnr_enh, ssim_enh = rmetrics(enhanced, reference)
    uiqm_orig, uciqe_orig = nmetrics(original)
    uiqm_enh, uciqe_enh = nmetrics(enhanced)
    uiqm_ref, uciqe_ref = nmetrics(reference)

    print(f"Обработано: {filename}")

    return {
        'Image': input_image_path, 'Type': 'With Reference',
        'PSNR_Original': psnr_orig, 'SSIM_Original': ssim_orig,
        'PSNR_Enhanced': psnr_enh, 'SSIM_Enhanced': ssim_enh,
        'UIQM_Original': uiqm_orig, 'UCIQE_Original': uciqe_orig,
        'UIQM_Enhanced': uiqm_enh, 'UCIQE_Enhanced': uciqe_enh,
        'UIQM_Reference': uiqm_ref, 'UCIQE_Reference': uciqe_ref
    }


# Глобальный enhancer для последовательной обработки
enhancer = UnderwaterImageEnhancer()

images_no_reference = [
                          'LFT_3374', 'RGT_0242', 'T_S02951',
                          'T_S03674', 'T_S04856'
                      ] + [f"{i}" for i in range(1, 10)]


def main():
    # Инициализация списка для сбора данных
    results_data = []

    directory_raw = 'resources/uieb/raw'

    print("Начало параллельной обработки изображений с референсами...")

    # Получаем список файлов для обработки
    filenames = [f for f in os.listdir(directory_raw) if os.path.isfile(os.path.join(directory_raw, f))]

    # Параллельная обработка изображений с референсами
    with ProcessPoolExecutor(max_workers=12) as executor:
        # Запускаем задачи
        future_to_filename = {
            executor.submit(process_single_image, filename): filename
            for filename in filenames
        }

        # Собираем результаты по мере завершения
        for future in as_completed(future_to_filename):
            filename = future_to_filename[future]
            try:
                result = future.result()
                results_data.append(result)
            except Exception as exc:
                print(f'Ошибка при обработке {filename}: {exc}')

    print("Параллельная обработка завершена.")
    print("Начало последовательной обработки изображений без референсов...")

    # Обработка изображений без референсов (последовательно)
    for image_name in images_no_reference:
        input_image_path = f"resources/images/{image_name}.png"
        output_image_path = f"resources/results/mine/{image_name}.png"

        original = cv2.cvtColor(cv2.imread(input_image_path), cv2.COLOR_BGR2RGB)
        enhanced = cv2.cvtColor(enhance_image_io(input_image_path, output_image_path), cv2.COLOR_BGR2RGB)

        # Вычисление метрик
        uiqm_orig, uciqe_orig = nmetrics(original)
        uiqm_enh, uciqe_enh = nmetrics(enhanced)

        # Сохранение результатов
        results_data.append({
            'Image': input_image_path, 'Type': 'No Reference',
            'PSNR_Original': None, 'SSIM_Original': None,
            'PSNR_Enhanced': None, 'SSIM_Enhanced': None,
            'UIQM_Original': uiqm_orig, 'UCIQE_Original': uciqe_orig,
            'UIQM_Enhanced': uiqm_enh, 'UCIQE_Enhanced': uciqe_enh,
            'UIQM_Reference': None, 'UCIQE_Reference': None
        })

        print(image_name)

    # Сохранение всех результатов в CSV
    df_results = pd.DataFrame(results_data)
    df_results.to_csv('resources/image_quality_metrics.csv', index=False)

    print("Обработка завершена!")
    print(f"Визуальные отчеты сохранены в: resources/visual_reports/")
    print(f"Таблица с метриками сохранена в: resources/image_quality_metrics.csv")

    # Вычисляем средние изменения метрик
    print("\n=== СРЕДНИЕ ИЗМЕНЕНИЯ МЕТРИК ===")

    with_ref_df = df_results[df_results['Type'] == 'With Reference'].copy()
    no_ref_df = df_results[df_results['Type'] == 'No Reference'].copy()

    # Вычисляем все изменения
    changes = {
        'UIQM (до→после) с референсом': (with_ref_df['UIQM_Enhanced'] - with_ref_df['UIQM_Original']).mean(),
        'UCIQE (до→после) с референсом': (with_ref_df['UCIQE_Enhanced'] - with_ref_df['UCIQE_Original']).mean(),
        'UIQM (до→референс)': (with_ref_df['UIQM_Reference'] - with_ref_df['UIQM_Original']).mean(),
        'UCIQE (до→референс)': (with_ref_df['UCIQE_Reference'] - with_ref_df['UCIQE_Original']).mean(),
        'PSNR (до→после)': (with_ref_df['PSNR_Enhanced'] - with_ref_df['PSNR_Original']).mean(),
        'SSIM (до→после)': (with_ref_df['SSIM_Enhanced'] - with_ref_df['SSIM_Original']).mean(),
        'UIQM (до→после) без референса': (no_ref_df['UIQM_Enhanced'] - no_ref_df['UIQM_Original']).mean(),
        'UCIQE (до→после) без референса': (no_ref_df['UCIQE_Enhanced'] - no_ref_df['UCIQE_Original']).mean(),
        'UIQM (до→после) все изображения': (df_results['UIQM_Enhanced'] - df_results['UIQM_Original']).mean(),
        'UCIQE (до→после) все изображения': (df_results['UCIQE_Enhanced'] - df_results['UCIQE_Original']).mean()
    }

    # Выводим результаты
    for metric, value in changes.items():
        print(f"{metric}: {value:.4f}")

    # Сохраняем в таблицу
    changes_df = pd.DataFrame(list(changes.items()), columns=['Metric_Change', 'Average_Change'])
    changes_df.to_csv('resources/metrics_changes_summary.csv', index=False)
    print(f"\nСводка сохранена в: resources/metrics_changes_summary.csv")


if __name__ == '__main__':
    main()