# Gaming_Agent

[English](README.md) | Tiếng Việt

Mã nguồn làm việc cho cuộc thi Kaggle
[Generalist Gaming Agent](https://www.kaggle.com/competitions/generalist-gaming-agent).

Mục tiêu: viết **một agent duy nhất** chơi được nhiều game chưa từng thấy, chỉ nhìn
ảnh màn hình và gửi phím hoặc chuột. Mỗi quyết định phải xong trong tối đa 90 s,
và game vẫn chạy trong lúc agent suy nghĩ, nên agent càng nhanh thì càng có nhiều
hành động.

## Trạng thái

Dự án đang ở giai đoạn đầu. `submission/agent.py` hiện là agent mẫu của ban tổ chức
(mở màn hình bắt đầu rồi giữ phím mũi tên phải). Agent riêng chưa được viết.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `submission/agent.py` | Nơi viết agent. Harness chỉ gọi `Agent.step(obs, tools) -> Action`. Docstring đầu file mô tả đầy đủ hợp đồng quan sát, hành động và giới hạn thời gian. |
| `gga/` | Harness chạy cục bộ do cuộc thi cung cấp: trình duyệt, vòng lặp game, giao thức, chấm điểm (`runner.py`, `game.py`, `protocol.py`, `scoring.py`, ...). |
| `kaggle_evaluation/` | Cổng đánh giá của Kaggle, chạy agent trong container nộp bài. |
| `games.json` | Danh sách 4 game công khai (`asteroid_capitalist`, `blarglike`, `cavebots`, `off_line`) cùng mô tả và điểm tham chiếu. |
| `assets.sha256` | Giá trị băm để kiểm tra bản build game trong `assets/`. |
| `dataset_provenance.json` | Nguồn và phiên bản harness của bộ dữ liệu công khai. |

`gga/`, `kaggle_evaluation/`, `games.json`, `assets.sha256` và `dataset_provenance.json`
đến từ dữ liệu cuộc thi, không phải mã do dự án này viết, và tuân theo luật cuộc thi.

## Không có trong repo

Hai thư mục sau rất nặng và là dữ liệu của cuộc thi, nên bị `.gitignore` bỏ qua. Cần
tải từ trang cuộc thi trên Kaggle và đặt cạnh `games.json`:

- `assets/`: bản build web của các game. Kiểm tra bằng `python -m gga.assets verify`.
- `kit/`: trình duyệt Chromium và các gói cài sẵn, dùng cho chạy ngoại tuyến.

Notebook tham khảo của người khác cũng không được đưa vào repo.

## Chạy thử cục bộ

Cần `fastapi`, `uvicorn`, `pillow`. Ngoài Kaggle cần thêm `playwright` kèm Chromium.

```
# một game, 1 phút
python -m gga.runner --game off_line --agent submission/agent.py --minutes 1

# tất cả game công khai
python -m gga.runner --games all --agent submission/agent.py

# điểm từng game của một lần chạy
python -m gga.scoring --run runs/<thời_điểm>_<agent>
```

Agent có sẵn để thử vòng chạy gồm `random`, `idle` (xem `--agent` trong `gga/runner.py`). Mỗi lần chạy ghi vào `runs/` (gồm
`steps.jsonl` với `timings_s.agent`, `latency_frames`, `wall_latency_s` của từng bước).
Kết quả cục bộ không có điểm chính thức: bản game cục bộ không có bản sửa lỗi và seed cố
định của bản chấm.

## Hợp đồng của agent (tóm tắt)

- `Agent()` được tạo một lần, trước game đầu tiên. Tải model trong `__init__`.
- Cùng một `Agent` chơi lần lượt mọi game. `obs.elapsed_s` quay về gần 0 nghĩa là game
  mới, khi đó cần xóa trạng thái của game cũ.
- Game chạy 20 khung hình/giây, điểm quyết định cứ 4 khung (200 ms) một lần. Lệnh trả về
  có hiệu lực từ điểm lưới kế tiếp.
- Hành động: `click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `key_down`,
  `key_up`, `wait`, `sequence` (chương trình có thời gian) và `skip`.
- Quá 90 s cho một quyết định thì game kết thúc. Lỗi trong `step` sẽ phát `skip`.

## Hướng làm dự kiến

1. Lớp `Agent` chung: phát hiện game mới, reset trạng thái, gọi các thành phần con.
2. `ActorAgent`: nhìn ảnh, trả một hành động, ưu tiên nhanh.
3. `CoachAgent`: chạy nền, chậm hơn, ghi chú cho Actor.
4. Controller (code do Coach viết, chạy mỗi 0.2 s): chỉ thêm khi đo được là cần.

Đo `steps.jsonl` và độ trễ trước, rồi mới quyết định làm thêm tầng nào.

## Giấy phép

Mã do dự án này viết theo giấy phép MIT (xem `LICENSE`). Phần harness và dữ liệu cuộc thi
tuân theo luật và điều khoản của cuộc thi trên Kaggle.
