#!/usr/bin/python
# -*- encoding: utf-8 -*-

from model import BiSeNet
from face_dataset import FaceMask
import torch
import os
import os.path as osp
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import cv2

# Danh sách 19 lớp của CelebAMask-HQ theo thứ tự chuẩn
CLASSES = [
    'Background', 'Skin', 'L-Brow', 'R-Brow', 'L-Eye', 'R-Eye', 'Eye-G', 'L-Ear', 'R-Ear', 'Ear-R',
    'Nose', 'Mouth', 'U-Lip', 'L-Lip', 'Neck', 'Neck-L', 'Cloth', 'Hair', 'Hat'
]

def fast_hist(a, b, n):
    k = (a >= 0) & (a < n)
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n**2).reshape(n, n)

def evaluate(dspth='./data/CelebAMask-HQ', cp='79999_iter.pth'):
    n_classes = 19
    net = BiSeNet(n_classes=n_classes)
    save_pth = osp.join('res/cp', cp)
    
    # Ép tải lên CPU
    net.load_state_dict(torch.load(save_pth, map_location=torch.device('cpu')))
    net.eval()

    ds = FaceMask(dspth, mode='test')
    hist = np.zeros((n_classes, n_classes))

    print(f"--- Đang bắt đầu tính toán chỉ số cho 20 ảnh mẫu ---")
    with torch.no_grad():
        num_test = min(100 , len(ds))
        for i in range(num_test):
            img_tensor, label = ds[i]
            img_tensor = img_tensor.unsqueeze(0)
            
            out = net(img_tensor)[0]
            parsing = out.squeeze(0).cpu().numpy().argmax(0)
            
            # Tính toán ma trận nhầm lẫn (Confusion Matrix)
            hist += fast_hist(label.flatten(), parsing.flatten(), n_classes)
            print(f"Xử lý xong ảnh {i+1}/{num_test}")

    # 1. Tính Pixel Accuracy
    acc = np.diag(hist).sum() / hist.sum()
    
    # 2. Tính IoU cho từng lớp
    ious = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist) + 1e-10)
    
    # 3. Tính mIoU
    miou = np.nanmean(ious)

    print("\n" + "="*50)
    print("KẾT QUẢ ĐÁNH GIÁ CHI TIẾT (MODULE 2)")
    print("="*50)
    print(f"Tổng số ảnh kiểm tra: {num_test}")
    print(f"1. Pixel Accuracy (PA): {acc*100:.2f}%")
    print(f"2. Mean IoU (mIoU):     {miou:.4f}")
    print("-" * 50)
    print("3. IoU CHO TỪNG LỚP CHI TIẾT:")
    
    for idx, name in enumerate(CLASSES):
        print(f"   - {name.ljust(12)}: {ious[idx]:.4f}")
    
    print("="*50)

if __name__ == "__main__":
    evaluate()