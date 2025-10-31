import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import numpy as np

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_data(state):
    """加载指定州的数据"""
    baseline_file = f"{state}_predictions_baseline.csv"
    mechanism_file = f"{state}_predictions_m.csv"
    
    # 读取baseline数据
    baseline_df = pd.read_csv(baseline_file)
    baseline_df['Date'] = pd.to_datetime(baseline_df['Date'])
    
    # 读取mechanism数据
    mechanism_df = pd.read_csv(mechanism_file)
    mechanism_df['Date'] = pd.to_datetime(mechanism_df['Date'])
    
    return baseline_df, mechanism_df

def create_plot(state, baseline_df, mechanism_df):
    """为指定州创建可视化图表"""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 绘制三条线
    ax.plot(baseline_df['Date'], baseline_df['Predicted'], 
            label='Baseline', linewidth=2, color='blue', alpha=0.8)
    ax.plot(mechanism_df['Date'], mechanism_df['Predicted'], 
            label='Mechanism', linewidth=2, color='red', alpha=0.8)
    ax.plot(baseline_df['Date'], baseline_df['Ground_Truth'], 
            label='Ground Truth', linewidth=2, color='green', alpha=0.8)
    
    # 设置图表标题和标签
    ax.set_title(f'{state} State - True Case Rate Predictions', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('True Case Rate', fontsize=12)
    
    # 设置图例
    ax.legend(fontsize=11, loc='best')
    
    # 设置网格
    ax.grid(True, alpha=0.3)
    
    # 格式化x轴日期
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图表
    plt.savefig(f'{state}_predictions_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """主函数"""
    states = ['AZ', 'MA', 'NY']
    
    for state in states:
        print(f"正在处理 {state} 州的数据...")
        try:
            # 加载数据
            baseline_df, mechanism_df = load_data(state)
            
            # 创建图表
            create_plot(state, baseline_df, mechanism_df)
            
            print(f"{state} 州图表已生成并保存为 {state}_predictions_comparison.png")
            
        except Exception as e:
            print(f"处理 {state} 州时出错: {e}")
    
    print("所有图表生成完成！")

if __name__ == "__main__":
    main()
