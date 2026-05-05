import numpy as np
import unittest
from proposed_method import ProposedMethod


class TestProposedMethod(unittest.TestCase):
    """测试自研模型"""
    
    def setUp(self):
        """设置测试数据"""
        # 测试数据维度
        self.img_dim = 10
        self.txt_dim = 15
        self.hash_len = 8
        self.n_samples = 20
        
        # 生成随机测试数据
        self.init_img = np.random.randn(self.n_samples, self.img_dim)
        self.init_txt = np.random.randn(self.n_samples, self.txt_dim)
        self.init_label = np.random.randint(0, 2, size=(self.n_samples, 5))
        
        # 生成流数据
        self.batch_img = np.random.randn(10, self.img_dim)
        self.batch_txt = np.random.randn(10, self.txt_dim)
        self.batch_label = np.random.randint(0, 2, size=(10, 5))
        self.batch_mask = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0, 1])  # 标记掩码
    
    def test_init(self):
        """测试模型初始化"""
        model = ProposedMethod(
            img_dim=self.img_dim,
            txt_dim=self.txt_dim,
            hash_len=self.hash_len
        )
        self.assertEqual(model.img_dim, self.img_dim)
        self.assertEqual(model.txt_dim, self.txt_dim)
        self.assertEqual(model.hash_len, self.hash_len)
        self.assertIsNone(model.anchor_img)
    
    def test_init_train(self):
        """测试模型初始化训练"""
        model = ProposedMethod(
            img_dim=self.img_dim,
            txt_dim=self.txt_dim,
            hash_len=self.hash_len
        )
        model.init_train(self.init_img, self.init_txt, self.init_label, anchor_num=5)
        self.assertIsNotNone(model.anchor_img)
        self.assertIsNotNone(model.anchor_txt)
        self.assertIsNotNone(model.anchor_label)
    
    def test_online_update(self):
        """测试在线更新"""
        model = ProposedMethod(
            img_dim=self.img_dim,
            txt_dim=self.txt_dim,
            hash_len=self.hash_len
        )
        model.init_train(self.init_img, self.init_txt, self.init_label, anchor_num=5)
        
        # 执行在线更新
        model.online_update(self.batch_img, self.batch_txt, self.batch_label, self.batch_mask)
        
        # 验证模型仍然可以生成哈希码
        test_img = np.random.randn(5, self.img_dim)
        test_txt = np.random.randn(5, self.txt_dim)
        img_hash, txt_hash = model.generate_hash(test_img, test_txt)
        self.assertEqual(img_hash.shape, (5, self.hash_len))
        self.assertEqual(txt_hash.shape, (5, self.hash_len))
    
    def test_generate_hash(self):
        """测试生成哈希码"""
        model = ProposedMethod(
            img_dim=self.img_dim,
            txt_dim=self.txt_dim,
            hash_len=self.hash_len
        )
        model.init_train(self.init_img, self.init_txt, self.init_label, anchor_num=5)
        
        test_img = np.random.randn(5, self.img_dim)
        test_txt = np.random.randn(5, self.txt_dim)
        img_hash, txt_hash = model.generate_hash(test_img, test_txt)
        
        self.assertEqual(img_hash.shape, (5, self.hash_len))
        self.assertEqual(txt_hash.shape, (5, self.hash_len))
        # 验证哈希码值为1或-1
        self.assertTrue(np.all(np.abs(img_hash) == 1))
        self.assertTrue(np.all(np.abs(txt_hash) == 1))
    
    def test_get_stats(self):
        """测试获取统计信息"""
        model = ProposedMethod(
            img_dim=self.img_dim,
            txt_dim=self.txt_dim,
            hash_len=self.hash_len
        )
        model.init_train(self.init_img, self.init_txt, self.init_label, anchor_num=5)
        model.online_update(self.batch_img, self.batch_txt, self.batch_label, self.batch_mask)
        
        stats = model.get_stats()
        self.assertIn('avg_update_time', stats)
        self.assertIn('total_update_time', stats)
        self.assertIn('peak_memory', stats)
        self.assertIn('avg_memory', stats)


if __name__ == '__main__':
    unittest.main()