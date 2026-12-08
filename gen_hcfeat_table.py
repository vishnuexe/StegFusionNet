"""Build the HC feature-group ablation LaTeX table from results/ablation_hcfeat/summary.csv."""
import csv
rows = list(csv.DictReader(open('results/ablation_hcfeat/summary.csv')))
DS = ['boss_suniward_0.1', 'boss_hill_0.1', 'boss_wow_0.1',
      'coco_suniward_0.4', 'coco_hill_0.4', 'coco_wow_0.4']
G = [('full', 'None (full \\ours{})'), ('no_fft', 'FFT magnitude'), ('no_grad', 'Gradients $G_x,G_y$'),
     ('no_minmax', 'Min/max filters'), ('no_diff', 'Directional diff.\\ $D_h,D_v$'),
     ('no_lap', 'Laplacian'), ('no_noise', 'Noise residual'), ('no_haar', 'Haar HH'),
     ('no_lowpass', 'Gaussian low-pass')]
A = {(r['dataset'], r['config']): (100 * float(r['acc']), float(r['gc_iou_mean'])) for r in rows}
out = []
for g, name in G:
    cells, ds_ = [], []
    for d in DS:
        a = A[(d, g)][0]; base = A[(d, 'full')][0]; dl = a - base; ds_.append(dl)
        if g == 'full':
            cells.append(f'{a:.2f}')
        else:
            c = f'{a:.2f} {{\\scriptsize$({dl:+.2f})$}}'
            cells.append(f'\\textcolor{{red!70!black}}{{{c}}}' if dl <= -1.0 else c)
    di = sum(A[(d, g)][1] - A[(d, 'full')][1] for d in DS) / 6
    mean = '--' if g == 'full' else f'${sum(ds_)/6:+.2f}$'
    iou = f'{sum(A[(d, "full")][1] for d in DS)/6:.3f}' if g == 'full' else f'${di:+.3f}$'
    out.append(f'    {name} & ' + ' & '.join(cells) + f' & {mean} & {iou} \\\\')
    if g == 'full':
        out.append('    \\midrule')
body = '\n'.join(out)
tex = r"""\begin{table}[t]
  \centering
  \caption{\textbf{HC feature-group ablation.} Test accuracy (\%) of the full
    \ours{} (SRM{+}HC{+}Raw) when one group of hand-crafted maps is removed and the
    model is retrained (single run, seed 42). Parentheses: change in percentage
    points from the full model; drops of 1\,pp or more in red. Last two columns:
    mean accuracy change over the six settings and mean change in GradCAM IoU
    (full-model row: mean IoU).}
  \label{tab:hc_ablation}
  \footnotesize
  \setlength{\tabcolsep}{3pt}
  \resizebox{\textwidth}{!}{%
  \begin{tabular}{l cccccc cc}
    \toprule
    & \multicolumn{3}{c}{\textbf{BOSSbase\,1.01, 0.1\,bpp}} & \multicolumn{3}{c}{\textbf{COCO, 0.4\,bpp}} & & \\
    \cmidrule(lr){2-4}\cmidrule(lr){5-7}
    \textbf{Removed group} & S-UNI & HILL & WOW & S-UNI & HILL & WOW & \textbf{Mean $\Delta$Acc} & \textbf{$\Delta$IoU} \\
    \midrule
""" + body + r"""
    \bottomrule
  \end{tabular}%
  }
\end{table}
"""
open('results/ablation_hcfeat/hc_ablation_table.tex', 'w').write(tex)
print(tex)
