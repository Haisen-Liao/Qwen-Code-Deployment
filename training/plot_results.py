import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# BENCHMARK DATA (Pass@1 and Pass@10)
# ==========================================
models = ['Base Model', 'SFT (LoRA)', 'Expert-Iter (RL)']
pass_1_scores = [42.5, 53.0, 54.0]   # Actual Pass@1 scores
pass_10_scores = [64.0, 64.5, 66.0]  # Actual Pass@10 scores

def plot_chart():
    # Setup the bar positions
    x = np.arange(len(models))
    width = 0.35  # Width of the bars

    # Create the figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot bars
    rects1 = ax.bar(x - width/2, pass_1_scores, width, label='Pass@1', color='#4e79a7', alpha=0.9)
    rects2 = ax.bar(x + width/2, pass_10_scores, width, label='Pass@10', color='#f28e2b', alpha=0.9)

    # Add labels, title, and custom x-axis tick labels
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('MBPP Benchmark: Code Generation Performance', fontsize=14, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.legend(loc='upper right')
    
    # Set y-axis limit
    ax.set_ylim(0, 100)
    
    # Add grid lines behind bars
    ax.grid(axis='y', linestyle='--', alpha=0.3)

    # Function to attach a text label above each bar
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Add labels to both sets of bars
    autolabel(rects1)
    autolabel(rects2)

    # Adjust layout to prevent clipping
    fig.tight_layout()
    
    # Save the chart
    output_path = 'benchmark_results.png'
    plt.savefig(output_path, dpi=300)
    print(f"✅ Chart generated successfully: {output_path}")

if __name__ == "__main__":
    try:
        plot_chart()
    except ImportError:
        print("❌ Error: matplotlib is required. Please run: pip install matplotlib")