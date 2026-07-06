# GitHub upload steps

```bash
cd pso_ce_unet_github
git init
git add .
git commit -m "Initial reproducible PSO-CE U-Net-T-PSO implementation"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/pso-ce-unet-t-pso.git
git push -u origin main
```

After pushing, update the manuscript declaration:

```latex
\item \textbf{Code availability:} The source code, preprocessing scripts, PSO-CE
implementation, U-Net-T-PSO training pipeline, configuration files, random seeds,
split manifests, PSO search logs, and evaluation scripts are publicly available at:
\url{INSERT_REPOSITORY_LINK}.
```
