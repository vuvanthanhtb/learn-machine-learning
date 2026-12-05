---
objectives:
  - "Hiểu vì sao cần quản lý phiên bản và mô hình làm việc của Git"
  - "Dùng thành thạo các lệnh Git cơ bản và quy trình branch – pull request trên GitHub"
  - "Sử dụng dòng lệnh Unix/Linux để thao tác file, xử lý văn bản và quản lý tiến trình"
---

## Vì sao cần Git?

Không có quản lý phiên bản, ta sẽ có `model_final.py`, `model_final_v2.py`, `model_final_that_su.py`… **Git** là hệ thống quản lý phiên bản phân tán: lưu lại lịch sử thay đổi, cho phép quay lại phiên bản cũ, làm việc song song trên nhiều nhánh và cộng tác nhóm.

Ba vùng của Git:

```text
Working directory  --git add-->  Staging area  --git commit-->  Repository (.git)
                                                                  |  git push
                                                                  v
                                                            Remote (GitHub)
```

## Các lệnh Git cơ bản

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"

git init                       # khởi tạo repo
git clone <url>                # sao chép repo từ xa
git status                     # xem trạng thái
git add file.py                # đưa vào staging (git add . = tất cả)
git commit -m "Add sigmoid"    # tạo commit
git log --oneline --graph      # xem lịch sử
git diff                       # xem thay đổi chưa staged
git restore file.py            # hủy thay đổi trong working dir
git push origin main           # đẩy lên remote
git pull                       # kéo về & hợp nhất
```

### Branch và merge

```bash
git switch -c feature/naive-bayes   # tạo & chuyển sang nhánh mới
# ... sửa code, commit ...
git switch main
git merge feature/naive-bayes       # hợp nhất
git branch -d feature/naive-bayes
```

Khi hai nhánh sửa cùng một dòng, Git báo **conflict** — mở file, chọn nội dung giữa các dấu `<<<<<<<`, `=======`, `>>>>>>>`, rồi `git add` và `git commit`.

### Quy trình làm việc nhóm trên GitHub

1. Tạo nhánh cho mỗi tính năng.
2. Commit nhỏ, thông điệp rõ ràng (“Fix IoU when boxes do not overlap”).
3. Push và mở **Pull Request**, nhờ đồng đội review.
4. Merge vào `main` sau khi CI chạy qua.

**`.gitignore`** — đừng commit dữ liệu lớn, checkpoint mô hình, file bí mật:

```text
__pycache__/
.venv/
*.pt
data/raw/
.env
```

## Unix/Linux cho Data Science

Hầu hết server huấn luyện mô hình chạy Linux. Thành thạo terminal giúp bạn làm việc nhanh hơn nhiều.

### Điều hướng và quản lý file

```bash
pwd                      # thư mục hiện tại
ls -lah                  # liệt kê chi tiết, kể cả file ẩn
cd ~/projects            # chuyển thư mục
mkdir -p data/raw        # tạo thư mục lồng nhau
cp a.csv data/raw/       # sao chép (-r cho thư mục)
mv old.txt new.txt       # đổi tên / di chuyển
rm -r tmp/               # xóa (cẩn thận!)
```

### Xem và xử lý văn bản

```bash
head -n 5 data.csv               # 5 dòng đầu
tail -f train.log                # theo dõi log realtime
wc -l data.csv                   # đếm số dòng
grep -i "error" train.log        # tìm dòng chứa "error"
cut -d',' -f2 data.csv | sort | uniq -c | sort -nr | head   # đếm giá trị cột 2
cat a.txt b.txt > merged.txt     # gộp file
```

Pipe `|` nối đầu ra lệnh này vào đầu vào lệnh kia — đây là sức mạnh của Unix.

### Quyền, tiến trình và tài nguyên

```bash
chmod +x run.sh                  # cho phép thực thi
./run.sh
nohup python train.py > log.txt 2>&1 &   # chạy nền, không tắt khi thoát SSH
ps aux | grep python             # tìm tiến trình
kill <PID>
top / htop                       # CPU, RAM
nvidia-smi                       # GPU
df -h ; du -sh data/             # dung lượng đĩa
```

### Làm việc với server từ xa

```bash
ssh user@server
scp model.pt user@server:~/models/
tmux new -s train                # phiên terminal không mất khi rớt mạng
```

## Ứng dụng thực tế

- **Làm việc nhóm:** nhiều người cùng phát triển một dự án ML qua branch và pull request, có lịch sử để quay lại bất kỳ phiên bản nào.
- **Tái lập thí nghiệm:** gắn commit hash với từng lần huấn luyện để biết chính xác code nào đã tạo ra mô hình.
- **Huấn luyện trên server và cloud:** máy GPU gần như luôn chạy Linux; cần `ssh`, `tmux`, `nvidia-smi`, `grep`, `tail -f` để theo dõi quá trình train.
- **CI/CD:** GitHub Actions tự động chạy test, đóng gói và triển khai mô hình mỗi khi có commit mới.

```quiz
[
  {"q": "Lệnh nào đưa thay đổi vào staging area?", "options": ["git commit", "git add", "git push", "git stage-all"], "answer": 1},
  {"q": "Lệnh tạo và chuyển sang nhánh mới tên dev?", "options": ["git branch dev -s", "git switch -c dev", "git merge dev", "git checkout main dev"], "answer": 1},
  {"q": "Lệnh nào đếm số dòng của file data.csv?", "options": ["count data.csv", "wc -l data.csv", "len data.csv", "head -c data.csv"], "answer": 1},
  {"q": "File nào KHÔNG nên commit lên GitHub?", "options": ["README.md", "train.py", ".env chứa API key", "requirements.txt"], "answer": 2},
  {"q": "Lệnh xem tình trạng GPU NVIDIA?", "options": ["gpustat -all", "nvidia-smi", "lspci gpu", "top -g"], "answer": 1}
]
```
