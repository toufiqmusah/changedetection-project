"""Small black-background result figures, shared by CPU and GPU runs."""
import numpy as np
from project_utils import plotting


def panel(path, sample, prediction):
    plt = plotting()
    from matplotlib.patches import Patch
    valid, truth = sample['valid'], sample['mask'].astype(bool)
    pred = prediction.astype(bool)
    errors = np.zeros((*valid.shape, 3))
    errors[valid & truth & pred] = [34/255, 197/255, 94/255]
    errors[valid & ~truth & pred] = [239/255, 68/255, 68/255]
    errors[valid & truth & ~pred] = [59/255, 130/255, 246/255]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), facecolor='black')
    fig.subplots_adjust(left=.01, right=.99, bottom=.17, top=.9, wspace=.02)
    for ax, data, title in zip(axes, [sample['image'], truth & valid, pred & valid, errors],
                             ['Scene', 'Ground truth', 'Prediction', 'Errors']):
        ax.imshow(data, **({'cmap':'gray', 'vmin':0, 'vmax':1} if data.ndim == 2 else {}))
        ax.set_title(title, color='white', fontsize=11)
        ax.axis('off')
    fig.legend(handles=[Patch(color='#22c55e', label='True positive'),
                        Patch(color='#ef4444', label='False positive'),
                        Patch(color='#3b82f6', label='False negative')],
               loc='lower center', ncol=3, frameon=False, labelcolor='white')
    fig.savefig(path, dpi=150, facecolor='black')
    plt.close(fig)


def figures(output, history, rows):
    plt = plotting()
    if history:
        fig, ax = plt.subplots(figsize=(7, 3.5), facecolor='black')
        ax.set_facecolor('black')
        ax.plot([r['epoch'] for r in history], [r['validation_f1'] for r in history], color='#58c4dd')
        ax.set(xlabel='Epoch', ylabel='Validation F1', ylim=(0,1))
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white'); ax.yaxis.label.set_color('white')
        fig.tight_layout(); fig.savefig(output/'learning_curve.png', dpi=160, facecolor='black')
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), facecolor='black')
    ax.set_facecolor('black')
    ax.bar([r['category'] for r in rows], [r['f1'] for r in rows], color='#58c4dd')
    ax.set_ylim(0,1); ax.set_ylabel('Test F1', color='white'); ax.tick_params(colors='white')
    fig.tight_layout(); fig.savefig(output/'test_f1.png', dpi=160, facecolor='black')
    plt.close(fig)
