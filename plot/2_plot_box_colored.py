import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
import argparse
plt.rcParams["font.family"] = "DejaVu Sans"


def plot_p_value(ax,low,high):
    y_high=high-low
    y_pos=high-y_high*0.07
    ax.plot([2,10], [y_pos-y_high*0.04,y_pos-y_high*0.04], color='black', lw=1.5)
    ax.plot([1,6], [y_pos,y_pos], color='black', lw=1.5)

    ax.plot([1,1], [y_pos,y_pos-y_high*0.04], color='black', lw=1.5)
    ax.plot([6,6], [y_pos,y_pos-y_high*0.04], color='black', lw=1.5)
    sig_symbol = '***'
    ax.text(3.5, y_pos-y_high*0.02, sig_symbol, ha='center', fontsize=30)


def plot_boxplots(data, save_path, add_significance=False):
    noise_levels = sorted(data['Noise'].unique(), key=lambda x: float(x) if x != 'ups' else 0)

    metrics = ['MAE', 'PSNR', 'SSIM']
    metric_titles = ['Mean absolute error', 'Peak signal-to-noise ratio', 'Structural similarity index']
    y_labels = [r'MAE ($\times 10^{-2}$)', 'PSNR (dB)', 'SSIM']

    plt.rcParams['font.family'] = 'DejaVu Sans'

    colors = [
        "#5B7DB1",  # 淡蓝
        "#3A539B",  # 中蓝
        "#1F2F61",  # 深蓝
        "#828282",  # 浅灰
        "#4A4A4A",  # 深灰
    ]
    while len(colors) < len(noise_levels):
        colors *= 2
    colors = colors[:len(noise_levels)]

    # 如果有"ups"，把它设为黄色
    if "ups" in noise_levels:
        ups_index = noise_levels.index("ups")
        colors[ups_index] = "#f4a582"  # 金黄色

    fig, axes = plt.subplots(1, 3, figsize=(22, 6))
    roman_numerals = ['i', 'ii', 'iii']
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # ================== 核心修改区域 ==================
        if metric == 'MAE':
            # 数据范围 1.24~3.79。设置范围 1.0~4.5，步长 0.5。最上一格(4.0~4.5)留白
            axes[i].set_ylim(1.0, 4.5)
            axes[i].set_yticks(np.arange(1.0, 4.51, 0.5))  # 每0.5一个刻度，共8个刻度(7个格)
            if add_significance:
                plot_p_value(ax, 1.0, 4.5)
        elif metric == 'PSNR':
            # 数据范围 24.79~35.17。设置范围 24~38，步长 2。最上一格(36~38)留白
            axes[i].set_ylim(24, 38)
            axes[i].set_yticks(np.arange(24, 38.01, 2))  # 每2一个刻度，共8个刻度(7个格)
            if add_significance:
                plot_p_value(ax, 24, 38)
        elif metric == 'SSIM':
            # 数据范围 0.847~0.981。设置范围 0.82~1.03，步长 0.03。最上一格(1.00~1.03)留白
            axes[i].set_ylim(0.82, 1.03)
            axes[i].set_yticks(np.arange(0.82, 1.031, 0.03))  # 每0.03一个刻度，共8个刻度(7个格)
            if add_significance:
                plot_p_value(ax, 0.82, 1.03)
        # ==================================================

        box_data = []
        for level in noise_levels:
            values = pd.to_numeric(data[data['Noise'] == level][metric], errors='coerce').dropna().values
            if metric == 'MAE':
                values = values * 100
            box_data.append(values)

        bp = axes[i].boxplot(box_data, labels=noise_levels, patch_artist=True, showmeans=True,
                                meanprops=dict(marker='D', markerfacecolor='white', markeredgecolor='black', markersize=6,linewidth=2),
                                medianprops=dict(color='darkred', linewidth=1.5),
                                boxprops=dict(linewidth=2.0, color='black'),
                                whiskerprops=dict(color='gray', linewidth=2),
                                capprops=dict(color='gray', linewidth=2),
                                whis=[5, 95],showfliers=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.66)
        for j, flier in enumerate(bp['fliers']):
            flier.set_markerfacecolor(colors[j])
            flier.set_markeredgecolor(colors[j])  # 边缘颜色也设置一致
            flier.set_alpha(0.6)  # 保持相同的透明度
            flier.set_markersize(4)  # 可以调整大小

        ax.text(0.5, -0.08, f'{roman_numerals[i]}', transform=ax.transAxes, 
            fontsize=18, fontweight='bold', ha='center', va='top')
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.spines['right'].set_linewidth(1.5)
        ax.spines['top'].set_linewidth(1.5)

        ax.tick_params(axis='y', labelsize=16,width=1.5)
        ax.tick_params(axis='x', labelsize=16,width=1.5)
        ax.yaxis.grid(True, linestyle='--', alpha=0.7,linewidth=1.5)
        ax.set_ylabel(y_labels[i], fontsize=16)
        ax.set_title(metric_titles[i], fontsize=18, fontweight='bold')

    # 将图片保存到指定路径
    plt.savefig(save_path, bbox_inches='tight', format='svg')
    plt.close(fig)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_results_dir = os.path.join(script_dir, "results")

    parser = argparse.ArgumentParser(description="Plot SRNR evaluation boxplots.")
    parser.add_argument("--results-dir", default=default_results_dir)
    parser.add_argument("--csv", default=None,
                        help="Metrics CSV (default: <results-dir>/metrics_pred_vs_gt.csv).")
    parser.add_argument("--output", default=None,
                        help="Output SVG (default: <results-dir>/fig2.svg).")
    parser.add_argument("--add-significance", action="store_true",
                        help="Add the manuscript-specific significance annotation.")
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    csv_path = os.path.abspath(args.csv) if args.csv else os.path.join(
        results_dir, "metrics_pred_vs_gt.csv"
    )
    save_path = os.path.abspath(args.output) if args.output else os.path.join(
        results_dir, "fig2.svg"
    )

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Metrics CSV not found: {csv_path}. Run 1_compute_metrics_new.py first."
        )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    data = pd.read_csv(csv_path, encoding="utf-8-sig")
    required_columns = {"Noise", "MAE", "PSNR", "SSIM"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required CSV columns: {sorted(missing_columns)}")
    plot_boxplots(data, save_path, add_significance=args.add_significance)
    print(f"Plot saved to: {save_path}")


if __name__ == "__main__":
    main()
