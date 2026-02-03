import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import os.path as osp
import os
from PIL import Image
import numpy as np
import re # Thư viện hỗ trợ sắp xếp tự nhiên

def natural_sort_key(s):
    """
    Hàm hỗ trợ sắp xếp tên file theo thứ tự số tự nhiên:
    Giúp máy hiểu thứ tự: 1.jpg, 2.jpg, 10.jpg 
    Thay vì thứ tự chữ cái: 1.jpg, 10.jpg, 100.jpg
    """
    return [int(text) if text.isdigit() else text.lower() for text in re.split('([0-9]+)', s)]

class FaceMask(Dataset):
    def __init__(self, rootpth, mode='test'):
        super(FaceMask, self).__init__()
        self.rootpth = rootpth
        
        # 1. Lấy danh sách ảnh từ thư mục CelebA-HQ-img
        all_imgs = os.listdir(os.path.join(self.rootpth, 'CelebA-HQ-img'))
        
        # 2. ÉP BUỘC sắp xếp danh sách này theo số tự nhiên để khớp với folder mask
        self.imgs = sorted(all_imgs, key=natural_sort_key)
        
        # 3. Định nghĩa các phép tiền xử lý ảnh
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __getitem__(self, idx):
        # Lấy tên file ảnh dựa trên chỉ số idx đã được sắp xếp
        impth = self.imgs[idx]
        
        # Đọc và resize ảnh gốc về 512x512
        img = Image.open(osp.join(self.rootpth, 'CelebA-HQ-img', impth))
        img = img.resize((512, 512), Image.BILINEAR)
        
        # Tách tên file (ví dụ '10') để tìm đúng file mask tương ứng '10.png'
        filename = os.path.splitext(impth)[0]
        label_pth = osp.join(self.rootpth, 'mask', filename + '.png')
        
        # Kiểm tra xem file mask có tồn tại không để tránh lỗi dừng chương trình
        if not os.path.exists(label_pth):
            # Nếu thiếu mask, tạo một mảng 0 (đen hoàn toàn) làm mask giả
            label = np.zeros((512, 512))
        else:
            # Đọc file mask chuẩn (Ground Truth)
            label = Image.open(label_pth).convert('P')
            label = np.array(label).astype(np.int64)
            
        # Chuyển đổi ảnh sang dạng Tensor để đưa vào Model BiSeNet
        img_tensor = self.to_tensor(img)
        
        return img_tensor, label

    def __len__(self):
        # Trả về tổng số lượng ảnh có trong danh sách
        return len(self.imgs)