import os
import matplotlib.pyplot as plt


class Visualizer:
    """
    专门负责实验结果的可视化绘制
    """

    @staticmethod
    def plot_comparison(results, output_dir, K, filename="Comparison_Plot.png",
                        ylabel="Log10(Relative MSE)", title=None):
        """
        绘制多策略对比图
        :param results: 包含 {'label': str, 'n': list, 'err': list} 的字典列表
        :param output_dir: 保存目录
        :param K: 参数维度 (用于标题默认值)
        :param filename: 保存的文件名
        :param ylabel: y轴标签
        :param title: 标题（可选）
        """
        if not results:
            print("⚠️ No results to plot.")
            return

        plt.figure(figsize=(10, 7))

        markers = ['o', 's', '^', 'D', 'v', 'p', '*']
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']

        for i, res in enumerate(results):
            if not res.get('n') or not res.get('err'):
                continue

            mk = markers[i % len(markers)]
            clr = colors[i % len(colors)]

            label_lower = res['label'].lower()
            if "static" in label_lower or "global" in label_lower:
                ls = '--'
                alpha = 0.7
            else:
                ls = '-'
                alpha = 0.9

            plt.plot(
                res['n'], res['err'],
                marker=mk, color=clr, linestyle=ls,
                label=res['label'], linewidth=2, markersize=6, alpha=alpha
            )

        plt.xlabel("Number of Modes (N)", fontsize=12)
        plt.ylabel(ylabel, fontsize=12)

        if title is None:
            title = f"Method Comparison (K={K})"
        plt.title(title, fontsize=14)

        plt.grid(True, which="both", alpha=0.3, linestyle='--')
        plt.legend(loc='best', fontsize=10, framealpha=0.9)

        save_path = os.path.join(output_dir, filename)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"📊 Plot saved to: {save_path}")