import numpy as np
import os
import sys
sys.path.append('1_model')
from proposed_method import ProposedMethod
from utils import calc_mAP

# 简单测试模型基本功能
def test_basic_functionality():
    print("=== 测试模型基本功能 ===")
    
    # 创建随机测试数据
    img_dim = 128
    txt_dim = 64
    hash_len = 16
    
    # 生成随机数据
    init_img = np.random.randn(100, img_dim)
    init_txt = np.random.randn(100, txt_dim)
    init_label = np.random.randint(0, 2, size=(100, 10))
    
    query_img = np.random.randn(20, img_dim)
    query_txt = np.random.randn(20, txt_dim)
    query_label = np.random.randint(0, 2, size=(20, 10))
    
    batch_img = np.random.randn(32, img_dim)
    batch_txt = np.random.randn(32, txt_dim)
    batch_label = np.random.randint(0, 2, size=(32, 10))
    batch_mask = np.random.randint(0, 2, size=32)
    
    print("创建模型...")
    model = ProposedMethod(
        img_dim=img_dim,
        txt_dim=txt_dim,
        hash_len=hash_len,
        enable_innovation1=False,
        enable_innovation2=False,
        enable_innovation3=False,
        use_adam=False
    )
    
    print("初始化训练...")
    model.init_train(init_img, init_txt, init_label, anchor_num=10)
    
    print("生成哈希码...")
    img_hash, txt_hash = model.generate_hash(query_img, query_txt)
    print(f"图像哈希码形状: {img_hash.shape}")
    print(f"文本哈希码形状: {txt_hash.shape}")
    
    print("在线更新...")
    model.online_update(batch_img, batch_txt, batch_label, batch_mask)
    
    print("测试完成！模型基本功能正常")

if __name__ == "__main__":
    test_basic_functionality()
