import pandas as pd
import numpy as np
import semopy
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# ==========================================
# 1. 配置路径与环境
# ==========================================
file_path = r"E:\BaiduSyncdisk\虞一凡\【最近】地信大作业\CODE+DATA\panel_data_SEM.xlsx"
output_dir = r"E:\BaiduSyncdisk\虞一凡\【最近】地信大作业\CODE+DATA\SEM"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# --- 核心修复：强制设置中文字体 (Windows) ---
# 尝试查找微软雅黑，如果找不到则回退
font_path = "C:/Windows/Fonts/msyh.ttc"  # Windows 默认微软雅黑路径
if os.path.exists(font_path):
    my_font = fm.FontProperties(fname=font_path)
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    print("✅ 已加载中文字体：Microsoft YaHei")
else:
    # 备选方案
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial'] 
    print("⚠️ 未找到微软雅黑，尝试使用 SimHei")

plt.rcParams['axes.unicode_minus'] = False 
sns.set_style("whitegrid")

# ==========================================
# 2. 数据读取与清洗
# ==========================================
print("正在读取数据...")
try:
    df = pd.read_excel(file_path)
    # 修复：去除列名可能存在的空格
    df.columns = df.columns.str.strip()
except Exception as e:
    print(f"❌ 读取失败: {e}")
    exit()

# 筛选列
required_cols = [
    'region_id', 'year', 
    'ndvi_coverage',  
    'ntl_dn', 'builtup_ratio', 'road_density', 
    'gdp_total', 
    'elevation_mean', 'slope_mean', 'rain' 
]

# 检查缺失
missing = [c for c in required_cols if c not in df.columns]
if missing:
    print(f"❌ 缺少列: {missing}")
    exit()

data = df[required_cols].copy().dropna()

# 变量变换
for col in ['gdp_total', 'road_density', 'ntl_dn']:
    data[f'ln_{col}'] = np.log1p(data[col])

# ==========================================
# 3. SEM 模型定义
# ==========================================
model_desc = """
    # 测量模型
    Urban =~ ln_ntl_dn + builtup_ratio + ln_road_density
    Nature =~ elevation_mean + slope_mean + rain
    
    # 结构模型
    ndvi_coverage ~ Urban + Nature + ln_gdp_total
    
    # 残差相关 (这是解决模型不收敛的关键)
    ln_ntl_dn ~~ ln_gdp_total
    builtup_ratio ~~ ln_road_density
"""

target_years = [2015, 2019, 2024]
results_summary = [] 

print(f"\n🚀 开始 SEM 分析: {target_years}")

for year in target_years:
    print(f"\n---------------- {year} 年 ----------------")
    df_year = data[data['year'] == year].copy()
    
    # 检查样本量
    n_samples = len(df_year)
    print(f"样本量: {n_samples}")
    if n_samples < 20:
        print(f"⚠️ 样本量太少 (<20)，跳过，无法计算SEM。")
        continue

    # 标准化
    scaler = StandardScaler()
    # 确保只选取数值列进行标准化
    num_cols = ['ndvi_coverage', 'ln_ntl_dn', 'builtup_ratio', 'ln_road_density', 
                'elevation_mean', 'slope_mean', 'rain', 'ln_gdp_total']
    
    df_std = df_year.copy()
    df_std[num_cols] = scaler.fit_transform(df_year[num_cols])
    
    # --- 运行 SEM ---
    try:
        model = semopy.Model(model_desc)
        # obj='MLW' 通常比默认的 'ML' 更稳健
        res = model.fit(df_std, obj='MLW') 
        
        # 检查是否成功
        if not res.success:
            print(f"⚠️ 警告: 优化器未能完全收敛，结果可能不准确。")

        # 获取统计量 (std_est=True 获取标准化系数)
        stats = model.inspect(std_est=True)
        
        # 强制检查统计量是否为空
        if stats['p-value'].isnull().all():
            print("❌ 错误: 无法计算P值 (可能是因为数据共线性太高或样本太少)。")
            # 尝试备用求解器
            print("🔄 尝试切换求解器 (SLSQP)...")
            model.fit(df_std, obj='MLW', solver='SLSQP')
            stats = model.inspect(std_est=True)
        
        # 计算拟合指数
        try:
            indices = semopy.calc_stats(model)
            # 转换 indices (如果是 dict 或 series)
            if isinstance(indices, pd.Series):
                indices = indices.to_frame().T
            indices['Year'] = year
            indices['Type'] = 'Fit_Indices'
            results_summary.append(indices)
            print("✅ 拟合指数计算成功")
        except Exception as e:
            print(f"⚠️ 拟合指数计算失败: {e}")

        # 保存路径系数
        stats['Year'] = year
        stats['Type'] = 'Path_Coeffs'
        results_summary.append(stats)
        print("✅ 路径系数计算成功")
        
    except Exception as e:
        print(f"❌ 模型严重错误: {e}")

# ==========================================
# 4. 保存与可视化
# ==========================================
if results_summary:
    all_results = pd.concat(results_summary, ignore_index=True)
    
    # 1. 保存 Excel
    output_excel_path = os.path.join(output_dir, "[Result]_SEM_Fixed.xlsx")
    with pd.ExcelWriter(output_excel_path) as writer:
        # 分开保存
        path_coeffs = all_results[all_results['Type'] == 'Path_Coeffs']
        fit_indices = all_results[all_results['Type'] == 'Fit_Indices']
        
        path_coeffs.to_excel(writer, sheet_name='Path_Coefficients', index=False)
        fit_indices.to_excel(writer, sheet_name='Fit_Indices', index=False)
    
    print(f"\n💾 结果已保存至: {output_excel_path}")

    # 2. 可视化
    path_df = all_results[all_results['Type'] == 'Path_Coeffs'].copy()
    
    # 筛选
    plot_data = path_df[
        (path_df['op'] == '~') & 
        (path_df['lval'] == 'ndvi_coverage')
    ].copy()
    
    # 数据清洗：转数值
    plot_data['Estimate'] = pd.to_numeric(plot_data['Estimate'], errors='coerce')
    plot_data['p-value'] = pd.to_numeric(plot_data['p-value'], errors='coerce')
    
    name_map = {
        'Urban': '城市化 -> 植被',
        'Nature': '自然本底 -> 植被',
        'ln_gdp_total': 'GDP -> 植被'
    }
    plot_data['Path_Name'] = plot_data['rval'].map(name_map)
    
    # 绘图：柱状图
    plt.figure(figsize=(10, 6))
    bar = sns.barplot(data=plot_data, x='Year', y='Estimate', hue='Path_Name', palette='viridis')
    
    # 这里的 fontproperties 是为了确保图例和标题都用上中文字体
    plt.title('路径系数演变 (2015-2024)', fontproperties=my_font, fontsize=14)
    plt.legend(prop=my_font)
    plt.ylabel('标准化影响系数', fontproperties=my_font)
    plt.xlabel('年份', fontproperties=my_font)
    
    # 保存
    plt.savefig(os.path.join(output_dir, "[Result]_Chart_Fixed.png"), dpi=300, bbox_inches='tight')
    print("🖼️ 图片已保存 (中文已修复)")

    # ==========================================
    # 2.2 补充：绘制显著性热力图 (Significance Heatmap)
    # ==========================================
    print("\n🔥 正在绘制显著性热力图...")
    
    # 准备数据：透视表
    # index=路径名称, columns=年份, values=P值
    pivot_p = plot_data.pivot(index='Path_Name', columns='Year', values='p-value')
    
    # 检查是否有有效数据
    if not pivot_p.empty and pivot_p.notna().any().any():
        plt.figure(figsize=(9, 5))
        
        # 绘制热力图
        # cmap='RdYlGn_r': 倒置红黄绿。数值小(P<0.05)显绿色，数值大显红色
        # vmin=0, vmax=0.1: 重点关注 0~0.1 区间，超过0.1的都会显示为红色
        sns.heatmap(pivot_p, annot=True, fmt='.3f', cmap='RdYlGn_r', 
                    vmin=0, vmax=0.1, center=0.05,
                    linewidths=1, linecolor='white',
                    cbar_kws={'label': 'P-Value'})
        
        # 设置字体 (解决中文乱码)
        plt.title('SEM 路径系数显著性检验 (P-Value)', fontproperties=my_font, fontsize=14)
        plt.xlabel('年份', fontproperties=my_font, fontsize=12)
        plt.ylabel('路径关系', fontproperties=my_font, fontsize=12)
        
        # 单独设置刻度标签字体
        plt.yticks(fontproperties=my_font, rotation=0) 
        plt.xticks(fontproperties=my_font)
        
        # 保存图片
        heatmap_path = os.path.join(output_dir, "[Result]_Significance_Heatmap.png")
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        print(f"✅ 热力图已保存至: {heatmap_path}")
    else:
        print("⚠️ 警告: P值数据全为空，无法绘制热力图 (可能是模型未收敛导致)。")
    
else:
    print("❌ 未生成有效结果，请检查上方报错信息。")