import numpy as np
import unittest
from utils import calc_similarity, calc_dual_similarity, discrete_hash, calc_mAP


class TestUtils(unittest.TestCase):
    """测试工具函数"""
    
    def setUp(self):
        """设置测试数据"""
        # 测试标签数据
        self.label1 = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]])
        self.label2 = np.array([[1, 0, 0], [0, 1, 1], [1, 1, 1]])
        
        # 测试特征和投影矩阵
        self.feat = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        self.W = np.array([[1.0, -1.0], [2.0, -2.0], [3.0, -3.0]])
        
        # 测试哈希码和标签数据（用于mAP计算）
        self.query_hash = np.array([[1, -1, 1], [-1, 1, -1]])
        self.query_label = np.array([[1, 0], [0, 1]])
        self.database_hash = np.array([[1, -1, 1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1]])
        self.database_label = np.array([[1, 0], [1, 1], [0, 1], [1, 0]])
    
    def test_calc_similarity(self):
        """测试计算相似性矩阵"""
        result = calc_similarity(self.label1, self.label2)
        expected = np.array([[1, 1, 1], [-1, 1, 1], [1, 1, 1]])
        np.testing.assert_array_equal(result, expected)
    
    def test_calc_dual_similarity(self):
        """测试计算对偶相似性矩阵"""
        result = calc_dual_similarity(self.label1)
        self.assertEqual(result.shape, (3, 3))
        self.assertTrue(np.all(result >= -1) and np.all(result <= 1))
    
    def test_discrete_hash(self):
        """测试生成离散哈希码"""
        result = discrete_hash(self.feat, self.W)
        expected = np.array([[1, -1], [1, -1], [1, -1]])
        np.testing.assert_array_equal(result, expected)
    
    def test_calc_mAP(self):
        """测试计算mAP"""
        result = calc_mAP(self.query_hash, self.query_label, self.database_hash, self.database_label)
        self.assertGreaterEqual(result, 0)
        self.assertLessEqual(result, 1)


if __name__ == '__main__':
    unittest.main()