import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from Lab4.data.scripts.data_collection import collect
from Lab4.paths import REPORT, IMAGES

def eda():
    df = collect()
    fig, ax = plt.subplots()
    ax.hist(df.MEDV, bins=25, color='steelblue')
    ax.set(xlabel='MEDV (thousand USD)', ylabel='Count', title='Target distribution')
    fig.tight_layout(); fig.savefig(IMAGES/'target_distribution.png'); plt.close(fig)
    (REPORT/'data.html').write_text(f'''<!doctype html><meta charset="utf-8"><title>Lab4 Data</title><style>body{{font:16px Arial;margin:40px}}table{{border-collapse:collapse}}td,th{{padding:8px}}</style><h1>Lab4 — Boston Housing</h1><p>Rows: {len(df)} | Features: {df.shape[1]-1} | Missing: {df.isna().sum().sum()} | Duplicates: {df.duplicated().sum()}</p><p>Historical educational dataset; not suitable for actual property valuation. Contains ethically problematic variables.</p><img width="500" src="../images/output/target_distribution.png">{df.describe().round(3).to_html()}''', encoding='utf-8')

if __name__ == '__main__':
    eda()
