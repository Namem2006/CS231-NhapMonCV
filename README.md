# Phân đoạn khối u vú 3D trên ảnh DCE-MRI

Đồ án môn **CS231 – Nhập môn Thị giác máy tính**.

- Giảng viên: TS. Mai Tiến Dũng
- Nhóm thực hiện: Lưu Gia Huy (23520618), Đặng Quốc Nam (24521098), Đinh Khắc Phúc Nguyên (24521172)

## Bài toán

Cho khối ảnh MRI vú 3D của một ca ở hai pha **Pre** (trước tiêm thuốc tương phản) và **Post1** (sau tiêm), mô hình
trả về mặt nạ nhị phân 3D cùng kích thước, trong đó mỗi voxel là khối u (1) hoặc nền (0). Mặt nạ dự đoán càng
trùng với mặt nạ do bác sĩ khoanh thì càng tốt, đo bằng hệ số Dice.

Quy trình gồm năm bước:

```
Pre, Post1  →  tiền xử lý  →  2 kênh đầu vào  →  mạng 3D  →  bản đồ xác suất  →  hậu xử lý  →  mặt nạ khối u
```

## Phương pháp

**Tiền xử lý** (`src/data/preprocessing.py`). Đưa ảnh về hướng RAS, resample mọi pha về lưới 1 × 1 × 1 mm của Post1
(ảnh nội suy tuyến tính, mặt nạ nội suy láng giềng gần nhất), rồi chuẩn hóa z-score bằng một cặp (μ, σ) chung tính
trên mọi voxel của mọi pha trong ca. Toàn bộ trường nhìn được giữ nguyên.

**Đầu vào hai kênh.** Kênh 1 là Z(Post1), cho biết vị trí khối u và giải phẫu xung quanh. Kênh 2 là
Z(Post1) − Z(Pre), chỉ sáng ở vùng ngấm thuốc. Cấu hình `IP3` dùng cả hai kênh, `IP1` chỉ dùng kênh 1 và `IP2`
chỉ dùng kênh 2.

**Ba mạng phân đoạn** (`src/models/`), cùng đầu vào, dữ liệu và cách huấn luyện, đều huấn luyện từ đầu:

| Mạng | Mô tả | Số tham số |
|---|---|---|
| M1 | PlainConvUNet theo thiết kế nnU-Net, mốc so sánh | 31.2M |
| M2 | Attention U-Net: cổng chú ý ở các đường nối tắt | 16.7M |
| M3 | Swin UNETR: encoder Swin Transformer 3D, decoder CNN | 62.2M |

**Huấn luyện** (`src/data/dataset.py`, `src/losses.py`, `src/engine/trainer.py`).
- Mỗi bước huấn luyện lấy một khối 96 × 96 × 96 voxel; 50% số khối được đặt sao cho chứa một voxel khối u chọn ngẫu nhiên, 50% còn lại đặt ngẫu nhiên trên toàn ảnh.
- Tăng cường dữ liệu: lật mỗi trục (xác suất 0.5), xoay 90° (0.3), đổi cường độ ±10% (0.5).
- Hàm mất mát: `L = L_Dice + L_BCE`.
- AdamW (lr = 3e-4, weight decay = 1e-5), warmup 5 epoch rồi giảm theo cosine, tối đa 120 epoch, bf16, cắt gradient
  ở 1.0. Batch 8 (M3: batch 4, cộng dồn gradient 2 bước).
- Đánh giá trên tập validation mỗi 5 epoch bằng cả ảnh; giữ checkpoint có Dice validation cao nhất; dừng sớm sau
  epoch 40 nếu 25 epoch liên tiếp không cải thiện. Seed 42.

**Dự đoán trên cả ảnh** (`src/engine/inference.py`). Cửa sổ trượt 96³ chồng lấn 50%, ghép các cửa sổ bằng trọng số
Gaussian (phần giữa cửa sổ được tin hơn phần rìa), rồi qua sigmoid để có xác suất p ∈ [0, 1] ở từng voxel. Mặt nạ
thô là các voxel có p ≥ 0.5.

**Hậu xử lý** (`src/postprocessing.py`), gồm bốn bước hình học, không cần huấn luyện:
1. Lấy p ≥ 0.5 và tách thành các cụm liên thông 3D (26 láng giềng).
2. Chọn khối chính: cụm từ 150 mm³ trở lên có tổng xác suất lớn nhất.
3. Giữ thêm cụm khác nếu thỏa tất cả: thể tích ≥ 150 mm³ và ≥ 5% khối chính; có ít nhất một voxel p ≥ 0.7; cách
   khối chính không quá 40 mm; với ảnh hai vú thì cùng bên với khối chính.
4. Lấp lỗ rỗng 3D.

Ngưỡng xác suất (0.4, 0.5, 0.6) và khoảng cách tối đa (40, 50, 60 mm) được chọn trên tập validation
(`scripts/tune_postprocessing.py`); các tham số còn lại đặt cố định.

## Dữ liệu

Bộ dữ liệu công khai **MAMA-MIA** (Garrucho và cộng sự, *Scientific Data*, 2025, doi:10.1038/s41597-025-04707-4)
gồm 1506 ca DCE-MRI vú từ bốn bộ sưu tập TCIA (ISPY2, DUKE, ISPY1, NACT). Nhóm dùng 1480 ca, bỏ 26 ca thiếu thông tin
phân nhóm sinh học.

| Tập | DUKE | ISPY1 | ISPY2 | NACT | Tổng |
|---|---|---|---|---|---|
| Train | 168 | 85 | 722 | 28 | 1003 |
| Validation | 29 | 16 | 127 | 5 | 177 |
| Test | 91 | 65 | 131 | 13 | 300 |

Tập test giữ nguyên danh sách test chính thức của MAMA-MIA. Tập validation lấy 15% từ phần train chính thức,
phân tầng theo (phân nhóm bệnh học, bộ dữ liệu), seed 42 (`src/data/splits.py`).

## Độ đo đánh giá

| Độ đo | Ý nghĩa |
|---|---|
| Dice | độ chồng lấp giữa dự đoán và mặt nạ chuyên gia, 2·\|P ∩ G\| / (\|P\| + \|G\|) |
| HD95 (mm) | khoảng cách bề mặt phân vị 95, lấy chiều lớn hơn trong hai chiều đo |
| FP / ca | số cụm dự đoán không chạm khối u nào, trung bình mỗi ca |
| Lesion recall | tỉ lệ cụm khối u thật được dự đoán chạm tới |
| Số ca Dice = 0 | số ca mất hoàn toàn khối u |

Mọi so sánh đều ghép cặp trên cùng bệnh nhân: kiểm định Wilcoxon signed-rank và khoảng tin cậy 95% của hiệu Dice
trung bình bằng bootstrap, lấy mẫu lại trong từng bộ dữ liệu (`src/evaluation/`).

## Kết quả trên tập test (300 ca)

| Mạng | Mask | Dice | HD95 trung bình (mm) | FP / ca |
|---|---|---|---|---|
| M1 | thô | 0.699 | 91.7 | 10.99 |
| M1 | sau hậu xử lý | 0.721 | 23.2 | 0.20 |
| M2 | thô | 0.696 | 79.2 | 9.90 |
| M2 | sau hậu xử lý | 0.716 | 22.2 | 0.21 |
| M3 | thô | 0.655 | 94.3 | 10.47 |
| M3 | sau hậu xử lý | 0.669 | 30.8 | 0.25 |

Hậu xử lý giảm mạnh HD95 và số đốm dự đoán nhầm, nhưng làm tăng số ca mất hẳn khối u. M1 và M2 cho kết quả ngang
nhau (hiệu Dice M2 − M1 = −0.005, khoảng tin cậy 95% [−0.031, 0.023]), M3 thấp hơn.

## Cấu trúc thư mục

```
configs/config.yaml          cấu hình: đường dẫn, tiền xử lý, huấn luyện, hậu xử lý
src/
  data/                      splits.py, preprocessing.py, dataset.py
  models/                    nnunet3d.py (M1), attention_unet3d.py (M2), swin_unetr3d.py (M3), factory.py
  engine/                    trainer.py, inference.py
  evaluation/                metrics.py, statistics.py
  losses.py                  Dice + BCE
  postprocessing.py          hậu xử lý 4 bước
scripts/
  prepare_data.py            chia tập và tiền xử lý toàn bộ ca
  train.py                   huấn luyện một mạng
  evaluate.py                dự đoán, chấm điểm mask thô và mask sau hậu xử lý
  tune_postprocessing.py     dò tham số hậu xử lý trên validation
  compare.py                 bảng kết quả, kiểm định ghép cặp, kết quả theo nhóm
  make_figures.py            đường cong học và hình so sánh định tính
tests/                       kiểm thử đơn vị và kiểm thử huấn luyện nhỏ trên dữ liệu giả
```

## Cài đặt và chạy

Python 3.10–3.12. Huấn luyện cần GPU hỗ trợ bf16 (các bước còn lại chạy được trên CPU).

```bash
python -m pip install -r requirements.txt
```

Đặt dữ liệu MAMA-MIA theo cấu trúc dưới đây (đường dẫn có thể đổi trong `configs/config.yaml`):

```
data/raw/images/<CASE_ID>/<CASE_ID>_0000.nii.gz     Pre
data/raw/images/<CASE_ID>/<CASE_ID>_0001.nii.gz     Post1 (và các pha sau nếu có)
data/raw/segmentations/expert/<CASE_ID>.nii.gz      mặt nạ chuyên gia
data/raw/clinical_and_imaging_info.xlsx
data/raw/train_test_splits.csv
```

```bash
python scripts/prepare_data.py                                  # chia tập, tiền xử lý
python scripts/train.py --model M1                              # hoặc M2, M3
python scripts/evaluate.py --model M1 --split val               # dự đoán trên validation
python scripts/tune_postprocessing.py                           # dò tham số hậu xử lý
python scripts/evaluate.py --model M1 --split test              # đánh giá cuối trên test
python scripts/compare.py --split test                          # bảng kết quả và kiểm định
python scripts/make_figures.py curves
python scripts/make_figures.py cases --model M1 --cases <CASE_ID> --split test
```

Chạy kiểm thử:

```bash
python -m pytest
```

## Tài liệu tham khảo

1. Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*, Nature Methods, 2021. arXiv:1809.10486
2. Oktay et al., *Attention U-Net: Learning Where to Look for the Pancreas*, 2018. arXiv:1804.03999
3. Hatamizadeh et al., *Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images*, 2022. arXiv:2201.01266
4. Milletari et al., *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*, 2016. arXiv:1606.04797
5. Garrucho et al., *A large-scale multicenter breast cancer DCE-MRI benchmark dataset with expert segmentations*, Scientific Data, 2025. doi:10.1038/s41597-025-04707-4
