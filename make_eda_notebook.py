"""Builds notebooks/01_eda.ipynb (run from the repo root; executes it if nbclient is installed)."""
import nbformat as nbf

cells = [
    nbf.v4.new_markdown_cell("# 01 · Exploratory data analysis\n\nWhat the data looks like before any modelling: "
                             "volume and CTR over time, class imbalance, CTR by key fields, and the long-tailed "
                             "categorical values that motivate frequency thresholds and feature hashing."),
    nbf.v4.new_code_cell("import os, sys\nos.chdir('..') if os.path.basename(os.getcwd()) == 'notebooks' else None\n"
                         "sys.path.insert(0, 'src')\nimport polars as pl\nfrom IPython.display import Image, Markdown, display\n"
                         "from ctr.config import load_config, dataset_spec\nfrom ctr import eda\n"
                         "cfg = load_config(); spec = dataset_spec(cfg)\nlf = eda.load_events(cfg)\n"
                         "lf.head(5).collect()"),
    nbf.v4.new_markdown_cell("## Size, CTR and class imbalance\nPositives are a small minority, so accuracy is "
                             "meaningless (predicting 'no click' everywhere is >80% accurate). We evaluate with "
                             "AUC for ranking and log loss / normalized entropy for probability quality."),
    nbf.v4.new_code_cell("lf.select(pl.len().alias('rows'), pl.col('label').mean().alias('ctr'),\n"
                         "          pl.col('day').n_unique().alias('days')).collect()"),
    nbf.v4.new_code_cell("out = eda.plots(cfg)\ndisplay(Image(str(out / 'ctr_over_time.png')))"),
    nbf.v4.new_markdown_cell("The daily cycle in volume and CTR is why `hour_of_day` is a feature, and why the split "
                             "is by time: a random split would leak tomorrow's patterns into training."),
    nbf.v4.new_code_cell("display(Image(str(out / 'ctr_by_field.png')))"),
    nbf.v4.new_markdown_cell("## Cardinality and the long tail"),
    nbf.v4.new_code_cell("display(Image(str(out / 'long_tail.png')))\ndisplay(Markdown((out / 'eda_summary.md').read_text()))"),
    nbf.v4.new_markdown_cell("`device_ip` and `device_id` have hundreds of thousands of values, most seen a handful "
                             "of times: one-hot encoding them is infeasible and the rare ones carry no reliable signal. "
                             "Hence: hashing for these fields, a frequency threshold (`min_count`) elsewhere, and "
                             "count features (`log1p` of how often a device/IP appears) that turn the long tail "
                             "into a dense signal."),
    nbf.v4.new_markdown_cell("## Is the newest day different? (preview of drift)"),
    nbf.v4.new_code_cell("days = sorted(lf.select('day').unique().collect()['day'])\n"
                         "(lf.filter(pl.col('day').is_in(days[-3:])).group_by('day', 'device_type')\n"
                         "   .agg(pl.len().alias('n')).with_columns((pl.col('n') / pl.col('n').sum().over('day')).alias('share'))\n"
                         "   .collect().pivot(on='day', index='device_type', values='share').sort('device_type'))"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
path = "notebooks/01_eda.ipynb"
try:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
except ImportError:
    pass
nbf.write(nb, path)
print(f"wrote {path}")
