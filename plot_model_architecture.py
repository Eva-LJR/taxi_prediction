"""
Improved model architecture diagram for taxi flow prediction.
Vertical flow with clear blocks and arrows.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_block(ax, x, y, width, height, text, color='lightblue', fontsize=10):
    rect = patches.FancyBboxPatch((x, y), width, height,
                                  boxstyle="round,pad=0.1",
                                  edgecolor='black', facecolor=color,
                                  linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x + width/2, y + height/2, text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold')

def draw_arrow(ax, start, end):
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

def main():
    fig, ax = plt.subplots(1, 1, figsize=(8, 12))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 14)
    ax.axis('off')

    # Colors
    color_input = '#d9ead3'      # light green
    color_convlstm = '#cfe2f3'   # light blue
    color_norm = '#f9cb9c'       # light orange
    color_attn = '#ead1dc'       # light purple
    color_output = '#f4cccc'     # light red

    # Block dimensions
    block_w = 4.5
    block_h = 0.9
    x_center = (8 - block_w) / 2
    spacing = 0.7

    y = 12.5

    # Input
    draw_block(ax, x_center, y, block_w, block_h,
               'Input (6, 10, 20, 2)', color_input)
    y -= block_h + spacing
    draw_arrow(ax, (4, y + block_h + spacing/2), (4, y + block_h))

    # ConvLSTM1 + LayerNorm + Dropout (combine into one block for clarity)
    draw_block(ax, x_center, y, block_w, block_h,
               'ConvLSTM2D (64, 3×3) + LayerNorm + Dropout(0.2)', color_convlstm)
    y -= block_h + spacing
    draw_arrow(ax, (4, y + block_h + spacing/2), (4, y + block_h))

    # ConvLSTM2
    draw_block(ax, x_center, y, block_w, block_h,
               'ConvLSTM2D (128, 3×3) + LayerNorm + Dropout(0.2)', color_convlstm)
    y -= block_h + spacing
    draw_arrow(ax, (4, y + block_h + spacing/2), (4, y + block_h))

    # ConvLSTM3 (return_sequences=False)
    draw_block(ax, x_center, y, block_w, block_h,
               'ConvLSTM2D (128, 3×3, return_sequences=False) + LayerNorm', color_convlstm)
    y -= block_h + spacing
    draw_arrow(ax, (4, y + block_h + spacing/2), (4, y + block_h))

    # Spatiotemporal Attention
    draw_block(ax, x_center, y, block_w, block_h,
               'Spatiotemporal Attention (Channel + Spatial)', color_attn)
    y -= block_h + spacing
    draw_arrow(ax, (4, y + block_h + spacing/2), (4, y + block_h))

    # Conv2D output
    draw_block(ax, x_center, y, block_w, block_h,
               'Conv2D (2 filters, 3×3, linear)', color_output)
    y -= block_h + spacing
    draw_arrow(ax, (4, y + block_h + spacing/2), (4, y + block_h))

    # Output
    draw_block(ax, x_center, y, block_w, block_h,
               'Output (10, 20, 2)', color_output)

    # Title
    ax.text(4, 13.7, 'Model Architecture for Taxi Flow Prediction', ha='center',
            fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('results/model_architecture_fixed.png', dpi=200, bbox_inches='tight')
    plt.close()
    print("Saved: results/model_architecture_fixed.png")

if __name__ == '__main__':
    main()