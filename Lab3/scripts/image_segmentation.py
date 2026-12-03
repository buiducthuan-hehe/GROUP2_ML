import cv2
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def load_and_preprocess_image(image_path, target_size=(400, 400)):
    """
    Đọc ảnh bằng OpenCV, chuyển sang RGB, resize và chuyển thành mảng 2D.
    """
    # Đọc ảnh và chuyển BGR sang RGB
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Không tìm thấy ảnh tại: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize để giảm thời gian tính toán
    img_resized = cv2.resize(img, target_size)
    
    # Chuyển ảnh thành mảng pixel 2D (số pixel x 3 kênh màu)
    pixels_2d = img_resized.reshape((-1, 3))
    
    return img_resized, pixels_2d

def segment_image_kmeans(pixels_2d, original_shape, k=3):
    """
    Sử dụng K-Means phân cụm màu pixel và khôi phục ảnh.
    """
    # Phân cụm bằng K-Means
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(pixels_2d)
    
    # Lấy giá trị màu tâm cụm (centroid) và chuyển về kiểu uint8
    centroids = np.uint8(kmeans.cluster_centers_)
    labels = kmeans.labels_
    
    # Thay màu pixel theo centroid
    segmented_pixels = centroids[labels]
    
    # Khôi phục mảng 2D về kích thước ảnh gốc
    segmented_image = segmented_pixels.reshape(original_shape)
    
    return segmented_image, centroids

def plot_segmentation_results(original_img, pixels_2d, k_values=[2, 3, 5]):
    """
    Hiển thị ảnh gốc và ảnh phân đoạn thử các giá trị K.
    """
    plt.figure(figsize=(15, 5))
    
    # Hiển thị ảnh gốc
    plt.subplot(1, len(k_values) + 1, 1)
    plt.imshow(original_img)
    plt.title("Ảnh gốc")
    plt.axis('off')
    
    # Thử nghiệm với các giá trị K khác nhau
    for i, k in enumerate(k_values):
        segmented_img, _ = segment_image_kmeans(pixels_2d, original_img.shape, k=k)
        
        plt.subplot(1, len(k_values) + 1, i + 2)
        plt.imshow(segmented_img)
        plt.title(f"K-Means (K={k})")
        plt.axis('off')
        
    plt.tight_layout()
    plt.show()

def main():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    image_path = root / "images/input/sample.jpg"
    output_dir = root / "images/output"
    output_dir.mkdir(parents=True, exist_ok=True)

    original_img, pixels = load_and_preprocess_image(str(image_path))

    print("===== IMAGE SEGMENTATION =====")
    print("Image shape:", original_img.shape)
    print("Pixel matrix:", pixels.shape)

    for k in [2, 3, 5]:
        segmented, centroids = segment_image_kmeans(
            pixels, original_img.shape, k=k
        )

        output = output_dir / f"segmented_k{k}.png"
        plt.imsave(output, segmented)

        print(f"K={k}: Saved {output}")

    plot_segmentation_results(original_img, pixels)


if __name__ == "__main__":
    main()
