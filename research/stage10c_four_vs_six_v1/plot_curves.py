from research._paths import resolve as _ccv2_path
"""Standard Matplotlib loss plots from saved CSV files; no Torch or inference."""
import argparse
import csv
import json
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not args.output.is_absolute() or not args.output.resolve().is_relative_to(HERE):
        raise PermissionError('New Stage10C plot directory required')
    manifest = json.loads(args.manifest.read_text())
    if len(manifest['runs']) != 6 or {(r['seed'], r['windows']) for r in manifest['runs']} != {(seed, w) for seed in (1729, 2718, 31415) for w in (4, 6)}:
        raise ValueError('All six registered seed/window curves required')
    for r in manifest['runs']:
        if not Path(r['curves']).resolve().is_relative_to(HERE):
            raise PermissionError('Only Stage10C curves may be plotted')
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['MPLCONFIGDIR'] = str(args.output / 'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False}):
        (fig, axes) = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
        for (ax, seed) in zip(axes, (1729, 2718, 31415)):
            for (windows, color) in ((4, '#2568a0'), (6, '#dc7027')):
                run = next((r for r in manifest['runs'] if r['seed'] == seed and r['windows'] == windows))
                rows = list(csv.DictReader(Path(run['curves']).open()))
                epochs = [int(r['epoch']) for r in rows]
                ax.plot(epochs, [float(r['train_loss']) for r in rows], color=color, linestyle='--', linewidth=1, label=f'{windows} windows: training BCE')
                val = [float(r['validation_loss']) for r in rows]
                ax.plot(epochs, val, color=color, linewidth=1.3, label=f'{windows} windows: validation log loss')
                selected = epochs.index(run['best_epoch'])
                ax.scatter([epochs[selected]], [val[selected]], color=color, s=28, zorder=5)
            ax.set_title(f'Seed {seed}')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.15)
        axes[0].legend(frameon=False, fontsize=7)
        prefix = 'SYNTHETIC CHECK — no model results\n' if manifest.get('synthetic_check') else ''
        fig.suptitle(prefix + 'Four versus six windows: training and Portuguese validation')
        for suffix in ('png', 'pdf', 'svg'):
            fig.savefig(args.output / f'loss_curves.{suffix}', dpi=180)
        plt.close(fig)
if __name__ == '__main__':
    main()
