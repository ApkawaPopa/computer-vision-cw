import cv2
import numpy as np
from matplotlib import pyplot as plt

from metrics_calculation import rmetrics, nmetrics


class UnderwaterImageEnhancer:
    def __init__(self):
        self.alpha = 1.0  # параметр для компенсации каналов

    def white_balance(self, img):
        """
        Баланс белого с компенсацией красного и синего каналов
        """
        # Нормализация изображения к [0, 1]
        img_float = self.normalize(img)

        # Разделение каналов
        b, g, r = cv2.split(img_float)

        # Нормализация красного канала
        max_r = np.max(r)
        min_r = np.min(r)
        r = (r - min_r) / (max_r - min_r)

        # Вычисление средних значений
        mean_r = np.mean(r)
        mean_g = np.mean(g)
        mean_b = np.mean(b)

        # Компенсация красного канала
        r_compensated = r + self.alpha * (mean_g - mean_r) * (1 - r) * g

        # Компенсация синего канала (если нужно)
        if mean_b < mean_g:
            b_compensated = b + self.alpha * (mean_g - mean_b) * (1 - b) * g
        else:
            b_compensated = b

        # Объединение каналов
        balanced_img = cv2.merge([b_compensated, g, r_compensated])

        # Применение алгоритма серого мира
        balanced_img = self.gray_world(balanced_img)

        # Обеспечение корректного диапазона
        balanced_img = np.clip(balanced_img, 0, 1)

        return (balanced_img * 255).astype(np.uint8)

    def gray_world(self, img):
        """
        Алгоритм серого мира для балансировки цвета
        """
        # Вычисляем средние значения по каждому каналу
        avg_b = np.mean(img[:, :, 0])
        avg_g = np.mean(img[:, :, 1])
        avg_r = np.mean(img[:, :, 2])

        # Вычисляем общее среднее значение (серый мир)
        avg_gray = (avg_b + avg_g + avg_r) / 3.0

        # Вычисляем коэффициенты коррекции
        scale_b = avg_gray / avg_b
        scale_g = avg_gray / avg_g
        scale_r = avg_gray / avg_r

        # Применяем коррекцию к каждому каналу
        corrected_b = img[:, :, 0] * scale_b
        corrected_g = img[:, :, 1] * scale_g
        corrected_r = img[:, :, 2] * scale_r

        return cv2.merge([corrected_b, corrected_g, corrected_r])

    def apply_clahe(self, img):
        """
        Применение CLAHE (Contrast Limited Adaptive Histogram Equalization)
        """
        # Преобразование в цветовое пространство LAB
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # Применение CLAHE к L-каналу
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16))
        l_clahe = clahe.apply(l)

        # Объединение каналов
        lab_clahe = cv2.merge([l_clahe, a, b])

        # Обратное преобразование в BGR
        return cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)

    def gamma_correction(self, img, gamma):
        """
        Гамма-коррекция
        """
        # Нормализация к [0, 1]
        img_normalized = self.normalize(img)

        # Применение гамма-коррекции
        corrected = np.power(img_normalized, gamma)

        return (corrected * 255).astype(np.uint8)

    def sharpen_image(self, img):
        """
        Повышение резкости изображения по формуле: S = I + N{I - G*I}
        где:
        - I - исходное изображение
        - G*I - версия изображения, размытая гауссовым фильтром
        - N{} - оператор линейной нормализации (растяжение гистограммы) со смещением
        - S - резкое изображение
        """
        # Преобразуем изображение в float и нормализуем до [0, 1]
        I = self.normalize(img)

        # Применяем гауссово размытие (G*I)
        blurred = cv2.GaussianBlur(I, (3, 3), sigmaX=3.5)

        # Вычисляем разность I - G*I
        difference = I - blurred

        # Применяем линейную нормализацию N{} со смещением к разности
        diff_normalized = self.normalize(difference) * 2 - 1

        # Вычисляем резкое изображение по формуле: S = I + N{I - G*I}
        sharpened = I + diff_normalized

        # Обеспечиваем корректный диапазон и преобразуем обратно
        sharpened = np.clip(sharpened, 0, 1)
        return (sharpened * 255).astype(np.uint8)

    def calculate_weight_maps(self, img1, img2):
        """
        Вычисление карт весов для двух входных изображений
        """
        # Преобразование в различные цветовые пространства
        img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        # Лапласиан контраст (WL)
        wl1 = self.laplacian_contrast_weight(img1_gray)
        wl2 = self.laplacian_contrast_weight(img2_gray)
        wl1 = self.normalize(wl1)
        wl2 = self.normalize(wl2)

        # Вес саленси (WS)
        ws1 = self.saliency_weight(img1)
        ws2 = self.saliency_weight(img2)
        ws1 = self.normalize(ws1)
        ws2 = self.normalize(ws2)

        # Вес насыщенности (WSat)
        wsat1 = self.saturation_weight(img1)
        wsat2 = self.saturation_weight(img2)
        wsat1 = self.normalize(wsat1)
        wsat2 = self.normalize(wsat2)

        # Агрегация карт весов
        w1 = (wl1 + ws1 + wsat1) / 3.0
        w2 = (wl2 + ws2 + wsat2) / 3.0

        # Нормализация весовых карт
        w1_normalized, w2_normalized = self.normalize_weight_maps(w1, w2)

        return w1_normalized, w2_normalized

    def normalize(self, a):
        a = a.astype(np.float32)
        min_a = np.min(a)
        max_a = np.max(a)
        return (a - min_a) / (max_a - min_a)

    def laplacian_contrast_weight(self, gray_img):
        """
        Вес лапласиана контраста
        """
        laplacian = cv2.Laplacian(gray_img.astype(np.float32), cv2.CV_32F)
        return np.abs(laplacian)

    def saliency_weight(self, img):
        """
        Вес саленси
        """
        blurred = cv2.GaussianBlur(img, (3, 3), sigmaX=3.5)

        # Преобразование в LAB
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # Вычисление средних значений
        mean_l = np.mean(l)
        mean_a = np.mean(a)
        mean_b = np.mean(b)

        # Вычисление саленси
        saliency = np.sqrt((l - mean_l) ** 2 + (a - mean_a) ** 2 + (b - mean_b) ** 2)
        return saliency

    def saturation_weight(self, img):
        """
        Вес насыщенности
        """
        img_float = self.normalize(img)

        b, g, r = cv2.split(img_float)

        # Вычисление яркости
        luminance = cv2.cvtColor(img_float, cv2.COLOR_BGR2GRAY)

        # Вычисление насыщенности
        saturation = np.sqrt(1 / 3 * ((r - luminance) ** 2 + (g - luminance) ** 2 + (b - luminance) ** 2))

        return saturation

    def normalize_weight_maps(self, w1, w2, delta=0.1):
        """
        Нормализация карты весов
        """
        w1_normalized = (w1 + delta) / (w1 + w2 + 2 * delta)
        w2_normalized = (w2 + delta) / (w1 + w2 + 2 * delta)
        return w1_normalized, w2_normalized

    def linear_fusion(self, img1, img2, w1, w2):
        fused = w1[:, :, np.newaxis] * img1 + w2[:, :, np.newaxis] * img2
        return np.clip(fused, 0, 255).astype(np.uint8)

    def enhance_image(self, original_img_bgr, reference_img_bgr=None):
        """
        Основная функция улучшения изображения
        """
        original_img_rgb = cv2.cvtColor(original_img_bgr, cv2.COLOR_BGR2RGB)
        if reference_img_bgr is not None:
            reference_img_rgb = cv2.cvtColor(reference_img_bgr, cv2.COLOR_BGR2RGB)
        else:
            reference_img_rgb = None

        enhanced_images = []
        metrics = []
        maxs = [0, 0]
        for gamma in [0.7, 0.9, 1 / 0.9, 1 / 0.7]:
            # 1. Баланс белого
            white_balanced = self.white_balance(original_img_bgr)

            # 2. Первое входное изображение: CLAHE + гамма-коррекция
            clahe_img = self.apply_clahe(white_balanced)
            input1 = self.gamma_correction(clahe_img, gamma)

            # 3. Второе входное изображение: повышение резкости
            input2 = self.sharpen_image(white_balanced)

            # 4. Вычисление карт весов
            w1, w2 = self.calculate_weight_maps(input1, input2)

            # 5. Слияние с использованием линейной комбинации
            enhanced_img_bgr = self.linear_fusion(input1, input2, w1, w2)
            enhanced_img_rgb = cv2.cvtColor(enhanced_img_bgr, cv2.COLOR_BGR2RGB)

            enhanced_images.append(enhanced_img_bgr)

            if reference_img_rgb is not None:
                psnr1, ssim1 = rmetrics(original_img_rgb, reference_img_rgb)
                psnr2, ssim2 = rmetrics(enhanced_img_rgb, reference_img_rgb)
                delta_psnr = psnr2 - psnr1
                delta_ssim = ssim2 - ssim1
                deltas = [delta_psnr, delta_ssim]
            else:
                uiqm1, uciqe1 = nmetrics(original_img_rgb)
                uiqm2, uciqe2 = nmetrics(enhanced_img_rgb)
                delta_uiqm = uiqm2 - uiqm1
                delta_uciqe = uciqe2 - uciqe1
                deltas = [delta_uiqm, delta_uciqe]

            maxs[0] = max(deltas[0], maxs[0])
            maxs[1] = max(deltas[1], maxs[1])
            metrics.append(deltas)

        best = -1e9
        enhanced_image = None
        for i in range(len(enhanced_images)):
            norm_sum = metrics[i][0] / max(maxs[0], 1) + metrics[i][1] / max(maxs[1], 1)
            if norm_sum > best:
                best = norm_sum
                enhanced_image = enhanced_images[i]

        return enhanced_image


# Пример использования
def main():
    # Инициализация улучшителя изображений
    enhancer = UnderwaterImageEnhancer()

    # Улучшение изображения
    try:
        original_img_bgr = cv2.imread('resources/images/7_img_.png')
        original_img_rgb = cv2.cvtColor(original_img_bgr, cv2.COLOR_BGR2RGB)
        reference_img_rgb = cv2.cvtColor(cv2.imread('resources/references/7_img_.png'), cv2.COLOR_BGR2RGB)
        enhanced_img_rgb = cv2.cvtColor(enhancer.enhance_image(original_img_bgr), cv2.COLOR_BGR2RGB)
        if reference_img_rgb is not None:
            psnr1, ssim1 = rmetrics(original_img_rgb, reference_img_rgb)
            psnr2, ssim2 = rmetrics(enhanced_img_rgb, reference_img_rgb)
            delta_psnr = psnr2 - psnr1
            delta_ssim = ssim2 - ssim1
            deltas = [delta_psnr, delta_ssim]
            print(deltas)
        else:
            uiqm1, uciqe1 = nmetrics(original_img_rgb)
            uiqm2, uciqe2 = nmetrics(enhanced_img_rgb)
            delta_uiqm = uiqm2 - uiqm1
            delta_uciqe = uciqe2 - uciqe1
            deltas = [delta_uiqm, delta_uciqe]
        plt.imshow(enhanced_img_rgb)
        plt.show()

    except Exception as e:
        print(f"Ошибка при обработке изображения: {e}")


if __name__ == "__main__":
    main()
