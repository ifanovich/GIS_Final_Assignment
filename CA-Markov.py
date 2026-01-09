import os
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from scipy.ndimage import convolve
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. 配置与路径
# ==========================================
BASE_DIR = r"E:\BaiduSyncdisk\虞一凡\【最近】地信大作业\CODE+DATA"
INPUT_LULC_DIR = os.path.join(BASE_DIR, "[washed]_15-24_landuse_tif")
DRIVER_DIR = os.path.join(BASE_DIR, "[Drivers]_Raster_2024")
OUTPUT_DIR = os.path.join(BASE_DIR, "[Result]_Simulation_2030")

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 文件路径
LULC_2015_PATH = os.path.join(INPUT_LULC_DIR, "2015_landuse_tif.tif")
# 假设2024年的文件名（请根据实际情况修改，如果没有2024就用最新的）
LULC_2024_PATH = os.path.join(INPUT_LULC_DIR, "2024_landuse_tif.tif") 

# 驱动因子列表
DRIVER_FILES = [
    'driver_gdp.tif', 'driver_pop.tif', 'driver_road.tif', 'driver_ntl.tif',
    'constraint_elevation.tif', 'constraint_slope.tif', 'constraint_relief.tif'
]

# 映射字典：将原始 Esri 10m Land Cover 映射为 3 大类
# 1: 建设用地 (Urban) -> 目标
# 2: 生态用地 (Eco) -> 主要被侵占对象
# 3: 其他用地 (Other) -> 保持相对稳定
RECLASS_MAP = {
    7: 1,  # Built area -> Urban
    2: 2, 4: 2, 5: 2, 11: 2, # Trees, Flooded, Crops, Rangeland -> Eco
    1: 3, 8: 3, 9: 3, 10: 3, 0: 0 # Water, Bare, Ice, Clouds -> Other
}

# ==========================================
# 2. 工具函数
# ==========================================
def read_raster(path):
    with rasterio.open(path) as src:
        return src.read(1), src.profile

def write_raster(path, data, profile):
    # 更新数据类型为整型（分类数据）
    profile.update(dtype=rasterio.uint8, count=1, nodata=0)
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(data.astype(rasterio.uint8), 1)

def reclassify_landuse(arr, mapping):
    """根据映射字典重分类土地利用"""
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for old_val, new_val in mapping.items():
        new_arr[arr == old_val] = new_val
    return new_arr

# ==========================================
# 3. 核心计算步骤
# ==========================================

def step1_markov_chain(lulc_start, lulc_end, years_diff=9):
    """计算马尔可夫转移矩阵和年均城市扩张需求"""
    print("Step 1: 计算马尔可夫转移矩阵...")
    
    # 扁平化并移除无效值
    valid_mask = (lulc_start > 0) & (lulc_end > 0)
    start_flat = lulc_start[valid_mask]
    end_flat = lulc_end[valid_mask]
    
    # 计算混淆矩阵 (Transition Matrix)
    # 类别：1=Urban, 2=Eco, 3=Other
    classes = [1, 2, 3]
    matrix = np.zeros((3, 3))
    
    for i, c_start in enumerate(classes):
        for j, c_end in enumerate(classes):
            # 计算从 c_start 变成 c_end 的像素数量
            count = np.sum((start_flat == c_start) & (end_flat == c_end))
            matrix[i, j] = count
            
    # 转为概率矩阵
    row_sums = matrix.sum(axis=1, keepdims=True)
    prob_matrix = matrix / row_sums
    
    # 计算年均城市扩张数量 (Urban Growth Quantity per Year)
    # 关注从 Non-Urban (2, 3) 变为 Urban (1) 的总像素数
    total_urban_gain = matrix[1, 0] + matrix[2, 0] # 错误逻辑修正：应该是 2->1 和 3->1
    total_urban_gain = matrix[1][0] # 等等，matrix[i,j] 是 start->end。
    # start=2(Eco) -> end=1(Urban): matrix[1, 0]
    # start=3(Other)-> end=1(Urban): matrix[2, 0]
    
    net_urban_growth = (np.sum(end_flat == 1) - np.sum(start_flat == 1))
    annual_growth_pixels = int(net_urban_growth / years_diff)
    
    # 保存转移矩阵
    df_trans = pd.DataFrame(matrix, index=['Urban_t0', 'Eco_t0', 'Other_t0'], 
                           columns=['Urban_t1', 'Eco_t1', 'Other_t1'])
    df_trans.to_excel(os.path.join(OUTPUT_DIR, "[Result]_Markov_Transition_Matrix.xlsx"))
    
    print(f"   - 2015-2024 年均城市新增像素: {annual_growth_pixels}")
    return annual_growth_pixels, prob_matrix

def step2_suitability_map(lulc_2024, driver_paths):
    """利用随机森林计算建设用地适宜性概率"""
    print("Step 2: 训练适宜性模型 (Random Forest)...")
    
    # 1. 准备训练数据
    # 读取所有驱动因子
    drivers_data = []
    driver_names = []
    
    rows, cols = lulc_2024.shape
    
    for path in driver_paths:
        fpath = os.path.join(DRIVER_DIR, path)
        if os.path.exists(fpath):
            arr, _ = read_raster(fpath)
            # 确保尺寸一致
            if arr.shape != (rows, cols):
                print(f"   [警告] {path} 尺寸不匹配，跳过")
                continue
            drivers_data.append(arr.flatten())
            driver_names.append(path.replace('.tif', '').replace('driver_', '').replace('constraint_', ''))
    
    X = np.array(drivers_data).T # (N_pixels, N_features)
    Y = lulc_2024.flatten()
    
    # 2. 采样训练 (避免内存溢出，随机采样 5% 的点)
    # 只关注：现在的 Urban(1) vs Non-Urban(2,3)
    valid_mask = (Y > 0)
    X_valid = X[valid_mask]
    Y_valid = Y[valid_mask]
    
    # 标签二值化：1=Urban, 0=Non-Urban
    Y_binary = (Y_valid == 1).astype(int)
    
    # 随机采样 50,000 个点进行训练
    if len(Y_binary) > 50000:
        idx = np.random.choice(len(Y_binary), 50000, replace=False)
        X_train = X_valid[idx]
        Y_train = Y_binary[idx]
    else:
        X_train, Y_train = X_valid, Y_binary
        
    # 3. 训练模型
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    rf.fit(X_train, Y_train)
    
    # 4. 输出特征重要性 (可视化)
    importances = rf.feature_importances_
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances, y=driver_names, palette='viridis')
    plt.title('Importance of Drivers for Urbanization')
    plt.savefig(os.path.join(OUTPUT_DIR, "[Result]_Driver_Importance.png"))
    plt.close()
    
    # 5. 生成全图适宜性概率
    # 分块预测以节省内存
    print("   - 生成全图适宜性概率图...")
    proba_map = np.zeros(Y.shape, dtype=np.float32)
    
    # 预测 "是Urban(1)" 的概率
    # 注意：这里我们只对非Urban区域感兴趣，但为了方便，预测全图
    # 这里为了快，还是用 Mask 预测
    # 实际预测时，我们只需要对 valid 的像素预测
    proba_valid = rf.predict_proba(X_valid)[:, 1] # Class 1 probability
    proba_map[valid_mask] = proba_valid
    
    suitability_raster = proba_map.reshape((rows, cols))
    
    # 保存适宜性图
    profile_out = read_raster(LULC_2024_PATH)[1]
    profile_out.update(dtype=rasterio.float32, count=1, nodata=0)
    with rasterio.open(os.path.join(OUTPUT_DIR, "[Result]_Urban_Suitability_2024.tif"), 'w', **profile_out) as dst:
        dst.write(suitability_raster, 1)
        
    return suitability_raster, driver_names

def step3_ca_simulation(lulc_init, suitability, annual_demand, years=5, scenario='Baseline', constraints=None):
    """
    CA迭代模拟
    :param constraints: 限制因子字典 {'slope': (raster, threshold)}
    """
    print(f"Step 3: 开始 CA 模拟 - 情景: {scenario}...")
    
    current_lulc = lulc_init.copy()
    rows, cols = current_lulc.shape
    
    # 邻域卷积核 (3x3 Moore Neighborhood)
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]])
    
    # 记录历年数据
    history_stats = []
    
    for t in range(1, years + 1):
        year = 2024 + t
        print(f"   - Simulating Year {year}...")
        
        # 1. 确定当年需求量 (Demand)
        # 简单假设：每年固定增长
        if scenario == 'Aggressive':
            demand = int(annual_demand * 1.2)
        elif scenario == 'Ecological':
            demand = int(annual_demand * 0.8)
        else:
            demand = annual_demand
            
        # 2. 计算邻域密度 (Neighborhood Effect)
        # 计算周围有多少个 Urban 像素
        is_urban = (current_lulc == 1).astype(int)
        neighbor_count = convolve(is_urban, kernel, mode='constant', cval=0)
        neighbor_effect = neighbor_count / 8.0 # 归一化 0-1
        
        # 3. 综合得分 (Total Score)
        # Score = Suitability + w * Neighbor + Random
        # w 通常取 0.1 - 0.5，这里取 0.3
        # 增加随机扰动 alpha
        random_noise = np.random.rand(rows, cols) * 0.05
        
        score = suitability + (0.3 * neighbor_effect) + random_noise
        
        # 4. 应用强制约束 (Constraints)
        # 只在非Urban区域进行扩张
        expandable_mask = (current_lulc != 1) & (current_lulc != 0) # 排除已有城市和无效值
        
        if scenario == 'Ecological' and constraints:
            # 读取坡度
            slope_arr = constraints['slope']
            # 坡度 > 25度 禁止建设 (Score = 0)
            expandable_mask = expandable_mask & (slope_arr < 25)
            # 还可以加入海拔限制等
        
        # 提取候选像素
        candidate_indices = np.where(expandable_mask)
        candidate_scores = score[candidate_indices]
        
        # 5. 分配变化 (Allocation)
        # 选取得分最高的 demand 个像素
        if len(candidate_scores) > demand:
            # 找到第 k 大的数
            # argpartition 比 argsort 快
            top_k_idx_local = np.argpartition(candidate_scores, -demand)[-demand:]
            
            # 映射回全图坐标
            target_rows = candidate_indices[0][top_k_idx_local]
            target_cols = candidate_indices[1][top_k_idx_local]
            
            # 更新状态
            current_lulc[target_rows, target_cols] = 1
        
        # 记录统计
        urban_pixels = np.sum(current_lulc == 1)
        history_stats.append({'Year': year, 'Scenario': scenario, 'Urban_Pixels': urban_pixels})
        
    return current_lulc, history_stats

# ==========================================
# 4. 主程序执行
# ==========================================

def main():
    # 1. 读取数据
    print("Reading Data...")
    if not os.path.exists(LULC_2024_PATH):
        # 如果没有2024数据，暂时用2015演示，实际请务必替换
        print("警告：未找到2024年数据，使用2015年数据代替2024进行演示（请替换文件！）")
        lulc_2024_raw, profile = read_raster(LULC_2015_PATH)
    else:
        lulc_2024_raw, profile = read_raster(LULC_2024_PATH)
        
    lulc_2015_raw, _ = read_raster(LULC_2015_PATH)
    
    # 2. 重分类
    lulc_2015 = reclassify_landuse(lulc_2015_raw, RECLASS_MAP)
    lulc_2024 = reclassify_landuse(lulc_2024_raw, RECLASS_MAP)
    
    # 3. 计算 Markov 需求
    annual_demand, trans_prob = step1_markov_chain(lulc_2015, lulc_2024)
    
    # 4. 计算适宜性
    suitability, driver_names = step2_suitability_map(lulc_2024, DRIVER_FILES)
    
    # 准备约束数据 (坡度)
    constraint_slope_path = os.path.join(DRIVER_DIR, 'constraint_slope.tif')
    if os.path.exists(constraint_slope_path):
        slope_arr, _ = read_raster(constraint_slope_path)
        constraints = {'slope': slope_arr}
    else:
        constraints = {}

    # 5. 运行三种情景
    scenarios = ['Baseline', 'Aggressive', 'Ecological']
    all_stats = []
    
    for sc in scenarios:
        res_lulc, stats = step3_ca_simulation(
            lulc_2024, suitability, annual_demand, 
            years=6, # 2025-2030 (6年)
            scenario=sc, 
            constraints=constraints
        )
        all_stats.extend(stats)
        
        # 保存结果 TIF
        out_name = f"[Result]_LULC_2030_{sc}.tif"
        write_raster(os.path.join(OUTPUT_DIR, out_name), res_lulc, profile)
        print(f"   -> Saved: {out_name}")
        
        # 可视化对比图
        plt.figure(figsize=(8, 8))
        # 自定义颜色: 0=空, 1=红(城), 2=绿(生态), 3=蓝(水/其他)
        cmap = plt.cm.get_cmap('Set1', 4)
        plt.imshow(res_lulc, cmap=cmap, vmin=0, vmax=3)
        plt.title(f"Predicted Land Use 2030 - {sc}")
        plt.colorbar(ticks=[0, 1, 2, 3], label='Land Use Class (1:Urban, 2:Eco, 3:Other)')
        plt.savefig(os.path.join(OUTPUT_DIR, f"[Result]_Map_2030_{sc}.png"))
        plt.close()

    # 6. 保存统计结果
    df_stats = pd.DataFrame(all_stats)
    df_stats.to_excel(os.path.join(OUTPUT_DIR, "[Result]_Scenario_Stats.xlsx"), index=False)
    
    # 绘制增长曲线
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_stats, x='Year', y='Urban_Pixels', hue='Scenario', marker='o')
    plt.title("Urban Expansion Trajectory (2025-2030)")
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "[Result]_Growth_Curve.png"))
    plt.close()
    
    print("\n=== 所有模拟任务完成 ===")
    print(f"结果保存在: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()