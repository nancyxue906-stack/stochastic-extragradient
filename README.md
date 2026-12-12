# Stochastic Extragradient Experiments

This project compares full-gradient extragradient (EG) with stochastic extragradient (SEG) methods on synthetic saddle-point problems. It examines how sample reuse, batch size, step sizes, and importance sampling affect convergence. The script generates all data locally.

## Project Materials

- [Project Paper](Final%20Project%20Paper.pdf)
- [Presentation Slides](slide%20gaoqixue.pdf)
- [Source Code](seg_experiments.py)
  
## Run the experiments

Open this folder in VS Code and use the integrated terminal. The quick run was tested with Python 3.12.

```bash
python -m pip install -r requirements.txt
python seg_experiments.py --quick --output quick_results
```

For the full experiments, run

```bash
python seg_experiments.py
```

The default settings use dimension 8, 256 components, a budget of 16,000 component evaluations, six replicates, and seed 42. Run `python seg_experiments.py --help` for available options.

## Results

The full run saves the following files in `seg_results/`. The quick command above uses a smaller budget and writes to `quick_results/` so the two runs stay separate.

| File | Contents |
| --- | --- |
| averaged_gap.png | Mean saddle gap versus iterations and component evaluations at two noise levels |
| bilinear_last_iterate.png | Last-iterate mean squared distance under different matrix spreads and noise levels |
| sampling_last_iterate.png | Sampling and step-size comparisons with positive curvature |
| curves.csv | Mean and standard error by panel, method, iteration, and component evaluation count |

Figures are saved directly to disk. Repeated runs in the same output folder overwrite the previous results.
