<div align="center">

# JetBot bám theo người

**Robot một camera bám đúng một người được chọn, và tự dừng khi không chắc người trước mặt là ai**

Đồ án CS532 · NVIDIA JetBot

[![Detector: YOLO26s + CrowdHuman](docs/badges/detector.svg)](scripts/train_crowdhuman.py)
[![Re-ID: OSNet-x0.5 + ByteTrack](docs/badges/reid.svg)](src/reid/)
[![Safety: Identity Guard, fail-closed](docs/badges/guard.svg)](src/following/guarded_lock.py)
[![Platform: Jetson Nano, TensorRT FP16](docs/badges/nano.svg)](onboard/)

[Chạy trên Nano](docs/ONBOARD.md) · [Hướng dẫn báo cáo](docs/HUONG_DAN_BAO_CAO.md) · [Kết quả](#benchmark) · [Ví dụ](#example) · [Chạy lại](#setup)

</div>

## Bài toán

Người dùng chọn một người, robot đi theo người đó và dừng cách khoảng 1 m. Khó ở chỗ khung hình hiếm khi chỉ có một người: có người cắt ngang, người bị che, người quay lưng hay đi vào chỗ tối. Một tracker thông thường sẽ gán lại ID và robot chạy theo người khác mà không biết.

Nhóm xử lý bằng cách tách hai việc: **tracker** đoán ai là ai từ frame này sang frame khác, còn **Identity Guard** so ngoại hình với ảnh mẫu của người đã chọn và chỉ cho robot chạy khi xác minh được. Không xác minh được thì lệnh chạy bằng 0 (fail-closed). Đổi lại, robot dừng nhiều hơn.

![Ảnh MOT17-10: khung xanh là người được chọn, Guard đã xác minh nên robot được phép chạy. Khung xám là những người khác mà detector thấy.](docs/figures/hero.jpg)

## Phương pháp

| Thành phần | Cách làm |
|---|---|
| **Phát hiện người** | YOLO26s, fine-tune thêm trên CrowdHuman bằng box toàn thân, kể cả phần bị che. Trên Nano dùng YOLOv8n-pose 288×480 vì cần keypoint để nhận cử chỉ giơ tay. [Script train](scripts/train_crowdhuman.py) |
| **Gán ID theo thời gian** | ByteTrack ghép cả box có điểm thấp, nên ID ít bị đứt khi người bị che một phần. [Cấu hình](configs/bytetrack_custom.yaml) |
| **Nhận dạng lại** | OSNet-x0.5 (pretrained MSMT17) biến mỗi người thành vector 512 chiều. V5 trộn khoảng cách ngoại hình với chuyển động. V5.1 chỉ giữ ảnh mẫu có chất lượng crop đủ tốt. [Mã nguồn](src/identity/) |
| **Identity Guard** | Giữ ảnh mẫu của người đã chọn. Mỗi frame trả về TRACKING, LOST, VERIFYING, REACQUIRED hoặc STOPPED; chỉ TRACKING và REACQUIRED được chạy. Track mới phải khớp ngưỡng chặt 5 frame liên tiếp. [Mã nguồn](src/following/guarded_lock.py) |
| **Điều khiển** | Controller theo pha (tiến, giữ khoảng cách, đi tiếp khi mất dấu ngắn), rồi driver giới hạn tốc độ, tăng tốc dần và dừng khi lệnh hoặc ảnh quá cũ. [Controller](src/following/controller.py) · [Driver](src/following/jetbot_driver.py) |

Có hai cách chạy dùng chung các thành phần trên. **AI trên PC** nhận ảnh từ xe qua WiFi, người dùng bấm chuột để chọn người (`demo_pc.py`). **AI trên Nano** chạy TensorRT FP16 ngay trên xe ở khoảng 14 FPS, người cần bám đứng trước camera và giơ hai tay (`onboard/run.py`).

## Dữ liệu và cách chia tập

**MOT17** (7 chuỗi train, bản FRCNN, 5 316 frame có ground truth) dùng để chấm tracking và quyết định của Guard. Mỗi chuỗi được chia đôi theo thời gian, giống quy trình val-half của ByteTrack: tracker chạy riêng từng nửa, mọi lựa chọn cấu hình làm trên nửa đầu, số báo cáo lấy ở nửa sau. [Đọc dữ liệu](src/data/mot17.py) · [Cache detector và Re-ID](src/evaluation/inference_cache.py)

**CrowdHuman** chỉ dùng để fine-tune detector. Không có ảnh nào của MOT17 được đưa vào train.

| Dữ liệu | Dùng để | Train | Chọn checkpoint | Chấm điểm |
|---|---|---|---|---|
| CrowdHuman | Fine-tune YOLO26s, 1 lớp người, box toàn thân | 15 000 ảnh · 339 565 người | 1 000 ảnh val cố định | 4 370 ảnh val · 99 481 người |
| MOT17 nửa đầu | Chọn detector, kích thước ảnh, ngưỡng | — | 7 chuỗi | — |
| MOT17 nửa sau | Báo cáo | — | — | 7 chuỗi |

Fine-tune 20 epoch ở ảnh 640 trên RTX 3050 Laptop 4 GB mất 3,95 giờ. Trên toàn bộ val CrowdHuman, model đạt **mAP50 0,859** và **mAP50-95 0,553**.

<a id="benchmark"></a>

## Kết quả

**IDF1** đo mức giữ đúng ID suốt chuỗi. **MOTA** gộp người bị bỏ sót, box sai và lần đổi ID. **Khóa nhầm** là tỉ lệ frame mà ID đang khóa nằm trên người khác, tức rủi ro robot đi theo nhầm người. Số dưới đây là nửa sau MOT17, gộp cả 7 chuỗi, detector ở confidence 0,10 và ảnh 1280.

| Detector | Cách ghép danh tính (V5.1) | IDF1 ↑ | MOTA ↑ | IDSW ↓ | Khóa nhầm ↓ |
|---|---|---:|---:|---:|---:|
| YOLO26s gốc (COCO) | Chỉ ngoại hình | 55,3% | 39,6% | 220 | 29,0% |
| YOLO26s gốc (COCO) | Chỉ chuyển động | 55,6% | 39,6% | **201** | 25,8% |
| YOLO26s gốc (COCO) | Trộn cố định | 57,3% | 39,6% | 226 | 14,7% |
| YOLO26s gốc (COCO) | Trộn thích nghi | 57,3% | 39,6% | 223 | 15,5% |
| YOLO26s + CrowdHuman | Chỉ ngoại hình | 62,7% | 52,6% | 262 | 32,2% |
| YOLO26s + CrowdHuman | Chỉ chuyển động | 63,6% | **52,7%** | 234 | 25,8% |
| YOLO26s + CrowdHuman | Trộn cố định | 65,5% | **52,7%** | 256 | **14,3%** |
| YOLO26s + CrowdHuman | Trộn thích nghi | **65,7%** | **52,7%** | 255 | **14,3%** |

Fine-tune trên CrowdHuman tăng **IDF1 thêm 8,4 điểm** và **MOTA thêm 13,1 điểm** (trộn thích nghi), vì detector thấy được nhiều người bị che hơn. Trộn ngoại hình với chuyển động giảm khóa nhầm khoảng một nửa so với chỉ dùng một nguồn, ở cả hai detector. IDSW tăng khi detector tốt hơn vì có thêm người được theo dõi. [Kết quả từng chuỗi và cách tái lập](docs/HUONG_DAN_BAO_CAO.md#41-benchmark-mot17)

![Cùng một frame MOT17-04. Khung xanh là người detector thấy, khung đỏ là người bị bỏ sót. Model gốc thấy 24/50 người, model fine-tune thấy 41/50.](docs/figures/detector-compare.jpg)

Frame trên được chọn vì có chênh lệch lớn nhất giữa hai model, nên không đại diện cho mức trung bình. Mức trung bình nằm ở bảng phía trên.

### Quyết định của Guard

Mỗi người trong ground truth lần lượt được chọn như khi bấm chuột. Từ đó đến khi người đó rời khung, phép đo chấm frame nào robot được chạy và chạy theo ai. **Bám nhầm** là số frame chạy theo người khác chia cho số frame được chạy. **Độ phủ** là số frame chạy đúng người chia cho số frame người đó có trong ground truth. [Script đo](scripts/guard_mot17.py)

| Detector | Cách bám | Bám nhầm ↓ | Độ phủ ↑ | Bám nhầm, người cao ≥ 1/3 khung ↓ | Độ phủ, người cao ≥ 1/3 khung ↑ |
|---|---|---:|---:|---:|---:|
| YOLO26s gốc | Chỉ theo ID ByteTrack | 17,8% | 47,3% | 9,0% | 59,5% |
| YOLO26s gốc | Guard như trên xe | 13,4% | 35,1% | **7,4%** | 38,5% |
| YOLO26s + CrowdHuman | Chỉ theo ID ByteTrack | 17,3% | **54,7%** | 15,3% | **66,6%** |
| YOLO26s + CrowdHuman | Guard như trên xe | **7,8%** | 30,5% | 12,9% | 19,7% |

Với detector fine-tune, Guard giảm bám nhầm từ 17,3% xuống **7,8%** trên 252 người. Nhóm người cao từ 1/3 khung trở lên gần với tầm nhìn của robot nhất, nhưng chỉ có khoảng 50 người, và ở nhóm này detector fine-tune lại kém detector gốc. Vì vậy robot vẫn dùng YOLO26s gốc cho tới khi đo lại trên video từ camera xe. [Toàn bộ số đo, cả nửa đầu](docs/HUONG_DAN_BAO_CAO.md#41b-identity-guard-trên-mot17)

<a id="example"></a>

## Ví dụ trên cùng một người

Người mặc áo đen trong MOT17-10 được chọn ở frame 328, frame đầu của nửa sau. Camera cầm tay di chuyển, và người này bị người khác che khuất. Ba khung dưới lấy từ đúng lần đo trong bảng trên, với detector fine-tune.

![Ba khung MOT17-10. Khung 1: Guard xác minh được nên robot chạy. Khung 2: người bị che, Guard cho dừng. Khung 3: ID của ByteTrack đã nằm trên người khác, robot vẫn dừng.](docs/figures/guard-example.jpg)

| Frame | Chỉ theo ID ByteTrack | Guard như trên xe |
|---|---|---|
| 368 | Đúng người | TRACKING, được chạy |
| 419 | Đúng người | LOST, dừng vì không xác minh được |
| 522 | **Sai người** | LOST, dừng |
| Cả đoạn (326 frame) | 94 frame đúng, **179 frame sai** | 78 frame đúng, **0 frame sai** |

Guard không bao giờ chạy theo người khác trong đoạn này. Cái giá là robot đứng yên trong phần lớn thời gian còn lại, vì người đã chọn không còn đủ rõ để xác minh.

<a id="setup"></a>

## Chạy lại

Chạy trên Windows với GPU NVIDIA, từ thư mục gốc của repo. Cài PyTorch bản CUDA hợp với GPU trước. MOT17 đặt ở `data/datasets/MOT17/`, CrowdHuman tải về `data/downloads/crowdhuman/`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-reid.txt -r requirements-dev.txt
python scripts/download_reid_weights.py --model osnet_x0_5_msmt17
python -m pytest -q

# Fine-tune detector: dừng an toàn bằng --stop, chạy lại cùng lệnh để train tiếp
python scripts/prepare_crowdhuman.py
python scripts/train_crowdhuman.py

# Bảng kết quả ở trên (nửa sau MOT17)
python main.py --mode v5_1 --all-sequences --ablation all --detector-confidence 0.10 --image-size 1280 --half second --weights runs/crowdhuman/yolo26s/weights/best.pt
python scripts/guard_mot17.py --half second --weights runs/crowdhuman/yolo26s/weights/best.pt
python scripts/make_readme_figures.py
```

| Muốn chạy | Bắt đầu ở đây |
|---|---|
| Bám người với xe thật, AI trên PC | `python demo_pc.py --source jetbot --driver jetbot --device cuda:0`, cấu hình ở [`configs/jetbot.yaml`](configs/jetbot.yaml) |
| Bám người với AI chạy ngay trên Nano | [Hướng dẫn on-board](docs/ONBOARD.md) |
| Phát lại video thật qua toàn bộ pipeline | `python scripts/replay_log.py logs/pc_<giờ>` ([script](scripts/replay_log.py)) |
| Mô phỏng vòng kín 8 kịch bản, không cần xe | `python scripts/sim_follow.py` ([script](scripts/sim_follow.py)) |
| Số liệu đầy đủ và cách viết báo cáo | [Hướng dẫn báo cáo](docs/HUONG_DAN_BAO_CAO.md) |

Ảnh minh họa lấy từ [MOT17](https://motchallenge.net/data/MOT17/) (Milan et al., 2016), giấy phép CC BY-NC-SA 3.0. [CrowdHuman](https://www.crowdhuman.org/) chỉ dùng cho nghiên cứu phi thương mại; repo không chứa ảnh của bộ này. Mã nguồn dùng [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [ByteTrack](https://github.com/ifzhang/ByteTrack) (Zhang et al., ECCV 2022), [OSNet / torchreid](https://github.com/KaiyangZhou/deep-person-reid) (Zhou et al., ICCV 2019) và [NVIDIA JetBot](https://github.com/NVIDIA-AI-IOT/jetbot).
