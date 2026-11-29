\# Xây dựng và đánh giá mô hình U-Net phân đoạn khu vực xây dựng từ ảnh Sentinel-2 tại Thành phố Hồ Chí Minh



Đồ án chuyên ngành, Khoa Công nghệ Thông tin, Trường Đại học Tài nguyên và Môi trường TP.HCM.



\- Sinh viên: Tằng Minh Hào (MSSV 1250080048, lớp 12\_DH\_CNPM1)

\- Giảng viên hướng dẫn: ThS. Từ Thanh Trí



\## Nội dung



\- Huấn luyện mô hình U-Net với bộ mã hóa ResNet34 trên 6 băng Sentinel-2 (B02, B03, B04, B08, B11, B12).

\- So sánh với phương pháp ngưỡng Otsu trên chỉ số NDBI.

\- Ứng dụng web (FastAPI, giao diện HTML/JavaScript): tải ảnh GeoTIFF, chọn phương pháp, xem kết quả và tải mặt nạ về.



Kết quả trên vùng kiểm tra cuối cùng (hàng 385–502): U-Net đạt IoU 0,829 và F1 0,906.



\## Cấu trúc thư mục



```

doanchuyennganh/

├── backend/          # Máy chủ FastAPI (main.py)

├── frontend/         # Giao diện web (index.html)

├── src/              # Tiền xử lý, chỉ số NDVI/NDBI, ngưỡng Otsu, hậu xử lý, đánh giá

├── data/             # Nhãn và ranh giới khu vực (ảnh lớn tải riêng, xem mục Dữ liệu)

├── outputs/          # Kết quả huấn luyện và dự đoán (trọng số tải riêng)

├── train.py          # Huấn luyện U-Net

├── evaluate.py       # Đánh giá trên vùng kiểm tra

├── run\_baseline.py   # Phương pháp ngưỡng Otsu trên NDBI

├── make\_hcmc\_mask.py # Tạo mặt nạ cho khu vực

├── reproject.py      # Chuyển hệ tọa độ

├── common.py

├── requirements.txt       # Thư viện cần cài

└── requirements-lock.txt  # Phiên bản chính xác của toàn bộ môi trường

```



\## Yêu cầu môi trường



\- Windows 10/11, Python 3.12.10.

\- Không cần GPU. Thực nghiệm chạy trên CPU; huấn luyện chia thành ba đợt, mỗi đợt 15 epoch.



\## Cài đặt



Mở PowerShell tại thư mục dự án và chạy:



```powershell

python -m venv venv

venv\\Scripts\\python.exe -m pip install -r requirements.txt

```



Nếu muốn tái lập đúng môi trường đã dùng, cài từ `requirements-lock.txt` thay cho `requirements.txt`.



\## Dữ liệu



\- Ảnh Sentinel-2 L2A từ bộ dữ liệu `COPERNICUS/S2\_SR\_HARMONIZED` trên Google Earth Engine, ghép trung vị các cảnh từ 01/01/2025 đến 31/03/2025, lọc cảnh có mây dưới 10%.

\- Nhãn sửa tay (`data/label.tif`), nhãn từ ngưỡng Otsu (`data/baseline\_poly.gpkg`) và ranh giới khu thử nghiệm (`data/hcmc\_cu\_boundary\_v2.geojson`) có sẵn trong repo.

\- Ảnh `hcmc\_cu\_s2\_v2.tif` (312 MB) không lưu trên GitHub. Tải tại: \[https://drive.google.com/drive/folders/1nLyS_xBgbVqACs767SnXkOCvju7m1MXK?usp=drive_link]. hcmc_cu_s2_v2.tif → đặt vào data/ scene_utm.tif → đặt vào data/ best_model.pth → đặt vào outputs/

\- Trọng số mô hình `best\_model.pth` (98 MB) tải tại: \[link Google Drive]. Đặt vào thư mục `outputs/`.

\- Script tạo ảnh ghép trên GEE: \[đường dẫn script hoặc link Colab].



\## Chạy chương trình



Huấn luyện mô hình:



```powershell

venv\\Scripts\\python.exe train.py

```



Đánh giá trên vùng kiểm tra:



```powershell

venv\\Scripts\\python.exe evaluate.py

```



Chạy phương pháp ngưỡng Otsu:



```powershell

venv\\Scripts\\python.exe run\_baseline.py

```



Chạy ứng dụng web:



```powershell

venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload

```



Sau đó mở trình duyệt tại `http://127.0.0.1:8000`.



\## Tác giả và giấy phép



Sinh viên thực hiện: Tằng Minh Hào. Mã nguồn phục vụ mục đích học tập và nghiên cứu trong đồ án.

