import pickle
import numpy as np
import math
import pandas as pd
import os
import sys
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.utils import shuffle
from scipy.optimize import minimize_scalar  # 用于数值优化


class AirCombatAssessor:
    def __init__(self, speed_angle_model_path, speed_height_model_path, angle_height_model_path):
        # ========== 新增：修复pickle模块路径问题 ==========
        self._fix_module_path()

        # 尝试加载模型，如果文件不存在，则从CSV训练并保存
        try:
            self.speed_angle_model = self.load_saved_model('speed_angle_model.pkl')
            self.speed_height_model = self.load_saved_model('speed_height_model.pkl')
            self.angle_height_model = self.load_saved_model('angle_height_model.pkl')
            print("✅ 模型从文件加载成功")
        except FileNotFoundError:
            print("⚠️  未找到模型文件，将从CSV数据训练并保存模型...")
            self.speed_angle_model = self.load_model(speed_angle_model_path, 'speed_angle')
            self.speed_height_model = self.load_model(speed_height_model_path, 'speed_height')
            self.angle_height_model = self.load_model(angle_height_model_path, 'angle_height')
        except Exception as e:
            print(f"⚠️  模型加载失败: {e}")
            print("🔄 将尝试从CSV数据重新训练模型...")
            try:
                self.speed_angle_model = self.load_model(speed_angle_model_path, 'speed_angle')
                self.speed_height_model = self.load_model(speed_height_model_path, 'speed_height')
                self.angle_height_model = self.load_model(angle_height_model_path, 'angle_height')
            except Exception as e2:
                print(f"❌ 从CSV训练模型也失败: {e2}")
                print("🔄 使用默认模型参数")
                self._initialize_default_models()

        # 权重
        self.weights = {
            'speed_angle': 1 / 3,
            'speed_height': 1 / 3,
            'angle_height': 1 / 3
        }

    def _fix_module_path(self):
        """修复pickle模块路径问题"""
        try:
            # 添加当前模块到sys.modules，解决pickle模块路径问题
            import air_combat_assessor
            if '__main__' not in sys.modules or sys.modules['__main__'].__name__ != 'air_combat_assessor':
                # 备份原始的__main__
                self._original_main = sys.modules.get('__main__')
                # 设置正确的模块路径
                sys.modules['__main__'] = air_combat_assessor
                print("🔧 已修复pickle模块路径")
        except Exception as e:
            print(f"⚠️  模块路径修复警告: {e}")

    def _initialize_default_models(self):
        """初始化默认模型参数（当所有模型加载失败时使用）"""
        print("📊 初始化默认模型参数...")

        # 创建简单的默认模型结构
        self.speed_angle_model = {
            'model': None,
            'scaler': None,
            'poly': None,
            'feature_engineer': self.engineer_features_speed_angle,
            'use_default': True
        }

        self.speed_height_model = {
            'model': None,
            'scaler': None,
            'poly': None,
            'feature_engineer': self.engineer_features_speed_height,
            'use_default': True
        }

        self.angle_height_model = {
            'model': None,
            'scaler': None,
            'poly': None,
            'feature_engineer': self.engineer_features_angle_height,
            'use_default': True
        }

    def load_saved_model(self, model_path):
        """从文件加载已保存的模型 - 增强版本，包含错误处理"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        try:
            # 临时修复pickle模块路径问题
            original_main = sys.modules.get('__main__')
            try:
                import air_combat_assessor
                sys.modules['__main__'] = air_combat_assessor

                with open(model_path, 'rb') as f:
                    model_data = pickle.load(f)

                print(f"✅ 成功加载模型: {model_path}")
                return model_data

            finally:
                # 恢复原始模块（如果需要）
                if original_main is not None and hasattr(original_main, '__name__'):
                    if original_main.__name__ != 'air_combat_assessor':
                        sys.modules['__main__'] = original_main

        except (AttributeError, ModuleNotFoundError) as e:
            print(f"⚠️  pickle模块路径问题，加载模型 {model_path} 失败: {e}")
            raise
        except Exception as e:
            print(f"❌ 加载模型文件 {model_path} 失败: {e}")
            raise

    def load_model(self, model_path, model_type):
        """加载模型及相关对象 - 增强版本，包含错误处理"""
        try:
            if model_type == 'speed_angle':
                degree = 5
                alpha = 0.1
                feature_engineer_func = self.engineer_features_speed_angle
                if not os.path.exists(model_path):
                    print(f"⚠️  CSV文件不存在: {model_path}，使用默认参数")
                    return self._create_default_model_dict(feature_engineer_func)
                df = pd.read_csv(model_path)
                X = df[['Speed Difference', 'Attack Angle Difference']].values
            elif model_type == 'speed_height':
                degree = 6
                alpha = 0.01
                feature_engineer_func = self.engineer_features_speed_height
                if not os.path.exists(model_path):
                    print(f"⚠️  CSV文件不存在: {model_path}，使用默认参数")
                    return self._create_default_model_dict(feature_engineer_func)
                df = pd.read_csv(model_path)
                X = df[['Speed Difference', 'Height Difference']].values
            elif model_type == 'angle_height':
                degree = 5
                alpha = 0.01
                feature_engineer_func = self.engineer_features_angle_height
                if not os.path.exists(model_path):
                    print(f"⚠️  CSV文件不存在: {model_path}，使用默认参数")
                    return self._create_default_model_dict(feature_engineer_func)
                df = pd.read_csv(model_path)
                boundary_df = self.generate_boundary_data()
                df = pd.concat([df, boundary_df], ignore_index=True)
                X = df[['Attack Angle Difference', 'Height Difference']].values
            else:
                raise ValueError("Invalid model_type")

            y = df['Result'].values

            # 特征工程和标准化
            X_engineered = feature_engineer_func(X)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_engineered)

            poly = PolynomialFeatures(degree=degree, include_bias=False)
            X_poly = poly.fit_transform(X_scaled)
            model = Ridge(alpha=alpha)
            model.fit(X_poly, y)
            print(f"✅ {model_type}模型训练成功")

            model_data = {
                'model': model,
                'scaler': scaler,
                'poly': poly,
                'feature_engineer': feature_engineer_func,
                'use_default': False
            }

            # 保存模型
            save_path = f"{model_type}_model.pkl"
            try:
                with open(save_path, 'wb') as f:
                    pickle.dump(model_data, f)
                print(f"💾 模型已保存到: {save_path}")
            except Exception as e:
                print(f"⚠️  模型保存失败: {e}")

            return model_data

        except Exception as e:
            print(f"❌ 训练{model_type}模型失败: {e}")
            print("🔄 使用默认参数")
            return self._create_default_model_dict(
                self.engineer_features_speed_angle if 'speed_angle' in model_type else
                (self.engineer_features_speed_height if 'speed_height' in model_type else
                 self.engineer_features_angle_height))

    def _create_default_model_dict(self, feature_engineer_func):
        """创建默认模型字典"""
        return {
            'model': None,
            'scaler': None,
            'poly': None,
            'feature_engineer': feature_engineer_func,
            'use_default': True
        }

    def engineer_features_speed_angle(self, X):
        """速度与角度模型的特征工程"""
        speed_diff, angle_diff = X[:, 0], X[:, 1]

        angle_advantage = 0.5 - (angle_diff / 360.0)
        speed_factor = speed_diff / 200.0
        angle_factor = np.cos(np.radians(angle_diff))
        speed_angle_interaction = -speed_factor * angle_factor
        speed_squared = (speed_diff / 200.0) ** 2
        angle_squared = (angle_diff / 180.0) ** 2

        return np.column_stack([
            X,
            angle_advantage.reshape(-1, 1),
            speed_angle_interaction.reshape(-1, 1),
            speed_squared.reshape(-1, 1),
            angle_squared.reshape(-1, 1),
            np.sign(speed_diff).reshape(-1, 1),
            angle_factor.reshape(-1, 1)
        ])

    def engineer_features_speed_height(self, X):
        """速度与高度模型的特征工程"""
        speed_diff, height_diff = X[:, 0], X[:, 1]
        energy_advantage = 0.5 * speed_diff ** 2 + 9.81 * height_diff
        relative_energy = np.abs(speed_diff) / (np.abs(height_diff) + 1)

        return np.column_stack([
            X,
            energy_advantage.reshape(-1, 1),
            relative_energy.reshape(-1, 1),
            np.sign(speed_diff).reshape(-1, 1),
            np.sign(height_diff).reshape(-1, 1)
        ])

    def engineer_features_angle_height(self, X):
        """角度与高度模型的特征工程"""
        angle_diff, height_diff = X[:, 0], X[:, 1]
        angle_rad = np.radians(angle_diff)
        height_abs = np.abs(height_diff)

        return np.column_stack([
            X,
            np.cos(angle_rad),
            np.exp(-np.abs(angle_diff) / 180),
            np.sign(height_diff) * np.log1p(height_abs),
            height_diff / 2000,
            np.sign(angle_diff),
            np.sign(height_diff)
        ])

    def generate_boundary_data(self):
        angle_ranges = [(-180, -150), (150, 180)]
        height_values = np.linspace(-2000, 2000, 50)
        boundary_data = []
        for angle_min, angle_max in angle_ranges:
            angles = np.linspace(angle_min, angle_max, 20)
            for height in height_values:
                for angle in angles:
                    if angle < -150:
                        win_rate = 0.8 + 0.2 * (abs(angle + 180) / 30)
                    else:
                        win_rate = 0.2 * (1 - (abs(angle - 180) / 30))
                    height_factor = 1 + (height / 4000)
                    win_rate = np.clip(win_rate * height_factor, 0, 1)
                    boundary_data.append({
                        'Attack Angle Difference': angle,
                        'Height Difference': height,
                        'Result': win_rate
                    })
        return pd.DataFrame(boundary_data)

    def predict_win_rate(self, model_dict, X_batch):
        """预测胜率 - 增强版本，支持默认模型"""
        try:
            # 检查是否使用默认模型
            if model_dict.get('use_default', False):
                return self._default_predict_win_rate(X_batch, model_dict)

            test_engineered = model_dict['feature_engineer'](X_batch)
            test_scaled = model_dict['scaler'].transform(test_engineered)
            test_poly = model_dict['poly'].transform(test_scaled)
            predictions = model_dict['model'].predict(test_poly)
            return np.clip(predictions, 0, 1)
        except Exception as e:
            print(f"⚠️  预测失败，使用默认方法: {e}")
            return self._default_predict_win_rate(X_batch, model_dict)

    def _default_predict_win_rate(self, X_batch, model_dict):
        """默认的胜率预测方法（当模型不可用时）"""
        # 根据特征工程函数判断输入类型
        if model_dict['feature_engineer'] == self.engineer_features_speed_angle:
            # 速度-角度模型的默认预测
            speed_diff = X_batch[:, 0]
            angle_diff = X_batch[:, 1]

            # 简单的规则：速度优势 + 角度优势
            speed_advantage = np.tanh(speed_diff / 100.0) * 0.5 + 0.5
            angle_advantage = np.exp(-np.abs(angle_diff) / 45.0)
            win_rate = 0.6 * speed_advantage + 0.4 * angle_advantage

        elif model_dict['feature_engineer'] == self.engineer_features_speed_height:
            # 速度-高度模型的默认预测
            speed_diff = X_batch[:, 0]
            height_diff = X_batch[:, 1]

            speed_advantage = np.tanh(speed_diff / 100.0) * 0.5 + 0.5
            height_advantage = np.tanh(height_diff / 1000.0) * 0.5 + 0.5
            win_rate = 0.5 * speed_advantage + 0.5 * height_advantage

        else:  # angle_height
            # 角度-高度模型的默认预测
            angle_diff = X_batch[:, 0]
            height_diff = X_batch[:, 1]

            angle_advantage = np.exp(-np.abs(angle_diff) / 45.0)
            height_advantage = np.tanh(height_diff / 1000.0) * 0.5 + 0.5
            win_rate = 0.5 * angle_advantage + 0.5 * height_advantage

        return np.clip(win_rate, 0, 1)

    def assess_situation(self, speed_diff, angle_diff, height_diff):
        """传统态势评估：基于三个子模型的加权求和"""
        X_speed_angle = np.array([[speed_diff, angle_diff]])
        X_speed_height = np.array([[speed_diff, height_diff]])
        X_angle_height = np.array([[angle_diff, height_diff]])

        p1 = self.predict_win_rate(self.speed_angle_model, X_speed_angle)[0]
        p2 = self.predict_win_rate(self.speed_height_model, X_speed_height)[0]
        p3 = self.predict_win_rate(self.angle_height_model, X_angle_height)[0]

        overall_situation = (self.weights['speed_angle'] * p1 +
                             self.weights['speed_height'] * p2 +
                             self.weights['angle_height'] * p3)
        return overall_situation, p1, p2, p3

    def assess_situation_from_csv(self, csv_path):
        df = pd.read_csv(csv_path)
        print(df.columns)
        required_columns = ['Speed_Difference', 'Attack_Angle_Difference', 'Height_Difference']
        if not all(col in df.columns for col in required_columns):
            raise ValueError("CSV文件缺少必要的列（Speed_Difference, Attack_Angle_Difference, Height_Difference）")

        results = []
        for index, row in df.iterrows():
            speed_diff = row['Speed_Difference']
            angle_diff = row['Attack_Angle_Difference']
            height_diff = row['Height_Difference']
            overall_situation, p1, p2, p3 = self.assess_situation(speed_diff, angle_diff, height_diff)
            results.append((overall_situation, p1, p2, p3))
        return results

    # ===== 新增统一量纲态势评估方法 =====
    # 以下方法默认参考基准为高度（'height'），可根据需要扩展为其他参考量

    def speed_to_height(self, delta_v, target_win_rate=0.5):
        """
        给定速度差和目标胜率，计算等价高度差
        """

        def objective(delta_h):
            pred = self.predict_win_rate(self.speed_height_model, np.array([[delta_v, delta_h]]))[0]
            return (pred - target_win_rate) ** 2

        result = minimize_scalar(objective, bounds=(-2000, 2000), method='bounded', options={'xatol': 1e-4})
        if not result.success:
            print(f"警告: speed_to_height 优化未收敛, delta_v={delta_v}, target_win_rate={target_win_rate}")
        return result.x

    def angle_to_height(self, delta_a, target_win_rate=0.5):
        """
        给定角度差和目标胜率，计算等价高度差
        """

        def objective(delta_h):
            pred = self.predict_win_rate(self.angle_height_model, np.array([[delta_a, delta_h]]))[0]
            return (pred - target_win_rate) ** 2

        result = minimize_scalar(objective, bounds=(-2000, 2000), method='bounded', options={'xatol': 1e-4})
        if not result.success:
            print(f"警告: angle_to_height 优化未收敛, delta_a={delta_a}, target_win_rate={target_win_rate}")
        return result.x

    def unified_reference_to_win_rate(self, total_equiv, reference='height'):
        """
        将总等价参考量转换为胜率，此处仅实现参考高度的情况
        """
        if reference == 'height':
            # 固定速度差为0，用速度-高度模型预测胜率
            return self.predict_win_rate(self.speed_height_model, np.array([[0, total_equiv]]))[0]
        else:
            raise NotImplementedError("目前只支持以高度为参考的统一量纲评估。")

    def assess_situation_unified(self, speed_diff, angle_diff, height_diff, reference='height', target_win_rate=0.5):
        """
        统一量纲态势评估方法1.0版本：
        将速度差和角度差转换为等价高度差后，与原始高度差叠加，再将总等价高度转换为胜率
        仅返回统一态势值（胜率）。
        """
        if reference == 'height':
            equiv_from_speed = self.speed_to_height(speed_diff, target_win_rate)
            equiv_from_angle = self.angle_to_height(angle_diff, target_win_rate)
            total_equiv = height_diff + equiv_from_speed + equiv_from_angle
            situation_value = self.unified_reference_to_win_rate(total_equiv, reference)
            return situation_value
        else:
            raise NotImplementedError("目前只支持以高度为参考的统一量纲评估。")

    def assess_situation_unified_improved(self, speed_diff, angle_diff, height_diff, reference='height'):
        """
        改进的统一量纲态势评估方法：
        1. 首先考虑速度差和角度差的关系，计算当前态势下的胜率
        2. 在这个胜率水平下，分别计算速度和角度对应的等效高度
        3. 将这些等效高度与实际高度叠加得到总优势
        4. 将总优势转换为最终胜率

        此方法解决了原始方法中没有考虑速度差与角度差相互关系的问题。
        """
        if reference == 'height':
            # 1. 计算当前速度差和角度差组合下的胜率
            current_win_rate = self.predict_win_rate(
                self.speed_angle_model,
                np.array([[speed_diff, angle_diff]])
            )[0]

            # 2. 在当前胜率水平下，计算等效高度
            equiv_from_speed = self.speed_to_height(speed_diff, current_win_rate)
            equiv_from_angle = self.angle_to_height(angle_diff, current_win_rate)

            # 3. 累加所有高度优势
            total_equiv = height_diff + equiv_from_speed + equiv_from_angle

            # 4. 将总等效高度转换为最终胜率
            final_situation = self.unified_reference_to_win_rate(total_equiv, reference)

            return final_situation
        else:
            raise NotImplementedError("目前只支持以高度为参考的统一量纲评估。")

    def win_rate_to_height(self, win_rate):
        """
        给定目标胜率，计算等价高度差
        用于处理可能出现的极端胜率值
        """

        def objective(delta_h):
            pred = self.predict_win_rate(self.speed_height_model, np.array([[0, delta_h]]))[0]
            return (pred - win_rate) ** 2

        # 扩大搜索范围以处理极端胜率
        result = minimize_scalar(objective, bounds=(-5000, 5000), method='bounded', options={'xatol': 1e-4})
        if not result.success:
            print(f"警告: win_rate_to_height 优化未收敛, win_rate={win_rate}")
            # 提供一个合理的回退值
            if win_rate > 0.5:
                return 1000  # 大优势
            elif win_rate < 0.5:
                return -1000  # 大劣势
            else:
                return 0  # 均势

        return result.x

    def unified_reference_to_win_rate_tactical(self, total_equiv):
        """
        将总等价高度差基于空战理论转换为态势值，边界为正负3000米

        参数:
        total_equiv: 总等价高度差(米)

        返回:
        态势值 (0-1之间)
        """

        # 极端情况处理
        if total_equiv >= 3000:
            return 1.0
        elif total_equiv <= -3000:
            return 0.0

        # 分段非线性映射
        if total_equiv > 0:
            # 正高度差(我方高度优势)，使用递减收益函数
            return 0.5 + 0.5 * (1 - math.exp(-total_equiv / 1200))
        else:
            # 负高度差(对方高度优势)，使用递增惩罚函数
            return 0.5 * math.exp(total_equiv / 1200)

    def assess_situation_unified_improved2(self, speed_diff, angle_diff, height_diff, reference='height'):
        """
        基于空战理论的改进统一量纲态势评估方法：
        1. 首先考虑速度差和角度差的关系，计算当前态势下的胜率
        2. 在这个胜率水平下，分别计算速度和角度对应的等效高度
        3. 将这些等效高度与实际高度叠加得到总优势
        4. 使用基于空战理论的非线性映射将总高度优势转换为最终胜率，边界为±3000米

        参数:
        speed_diff: 速度差 (m/s)
        angle_diff: 角度差 (度)
        height_diff: 高度差 (米)
        reference: 参考量纲，默认为'height'

        返回:
        态势值 (0-1之间)
        """
        if reference == 'height':
            # 1. 计算当前速度差和角度差组合下的胜率
            current_win_rate = self.predict_win_rate(
                self.speed_angle_model,
                np.array([[speed_diff, angle_diff]])
            )[0]

            # 2. 在当前胜率水平下，计算等效高度
            equiv_from_speed = self.speed_to_height(speed_diff, current_win_rate)
            equiv_from_angle = self.angle_to_height(angle_diff, current_win_rate)

            # 3. 累加所有高度优势
            total_equiv = height_diff + equiv_from_speed + equiv_from_angle

            # 4. 使用空战理论非线性映射将总等效高度转换为最终胜率
            final_situation = self.unified_reference_to_win_rate_tactical(total_equiv)

            return final_situation
        else:
            raise NotImplementedError("目前只支持以高度为参考的统一量纲评估。")