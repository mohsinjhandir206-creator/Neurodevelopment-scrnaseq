# scripts/production_pipeline.py
"""
Neurodevelopmental scRNA-seq Analysis Pipeline
Production-ready code with full error handling and beautiful visualizations
"""

import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os
import glob
import warnings
import re
from datetime import datetime
warnings.filterwarnings('ignore')

print("="*80)
print("🧠 NEURODEVELOPMENTAL scRNA-seq PIPELINE")
print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*80)

# ============================================
# 1. SETUP DIRECTORIES
# ============================================
os.makedirs('figures', exist_ok=True)
os.makedirs('figures/umap', exist_ok=True)
os.makedirs('figures/heatmaps', exist_ok=True)
os.makedirs('figures/trajectories', exist_ok=True)
os.makedirs('processed_data', exist_ok=True)

# ============================================
# 2. LOAD DATA
# ============================================
print("\n[1/6] Loading data...")

# Find data files
data_files = glob.glob('data/*.txt.gz')
if not data_files:
    print("❌ No data files found in 'data/' directory!")
    print("Please extract your data files first.")
    exit(1)

print(f"✅ Found {len(data_files)} files")

# Load all samples
all_data = []
sample_names = []

for file in data_files:
    try:
        name = os.path.basename(file).replace('.UMI_TPM_no_ERCC.txt.gz', '').replace('_gene_counts.txt.gz', '')
        df = pd.read_csv(file, compression='gzip', sep='\t', header=None)
        all_data.append(df[1].values)
        sample_names.append(name)
    except Exception as e:
        print(f"⚠️ Warning: Could not load {file}: {e}")

if not all_data:
    print("❌ No data could be loaded!")
    exit(1)

print(f"✅ Loaded {len(all_data)} samples")

# Get gene names
gene_names = pd.read_csv(data_files[0], compression='gzip', sep='\t', header=None)[0].values
print(f"✅ Total genes: {len(gene_names)}")

# Create AnnData object
X = np.array(all_data).T
adata = sc.AnnData(
    X.T,
    var=pd.DataFrame(index=gene_names),
    obs=pd.DataFrame(index=sample_names)
)

# ============================================
# 3. EXTRACT METADATA
# ============================================
print("\n[2/6] Extracting metadata...")

# Extract developmental stages
stages = []
for name in adata.obs.index:
    match = re.search(r'GW(\d+)', name)
    if match:
        stages.append(float(match.group(1)))
    else:
        stages.append(np.nan)

adata.obs['stage'] = stages
adata.obs = adata.obs.dropna(subset=['stage'])
adata = adata[adata.obs.index, :]

# Add stage labels
adata.obs['stage_label'] = adata.obs['stage'].astype(int).astype(str)
adata.obs['stage_label'] = 'GW' + adata.obs['stage_label']

# Add developmental periods
def get_period(x):
    if x < 12: return 'Early'
    elif x < 16: return 'Mid'
    elif x < 20: return 'Late'
    else: return 'Fetal'

adata.obs['period'] = adata.obs['stage'].apply(get_period)

print(f"✅ Samples: {adata.n_obs}")
print(f"✅ Stages: {sorted(adata.obs['stage'].unique())}")
print(f"✅ Periods: {adata.obs['period'].unique()}")

# ============================================
# 4. PREPROCESSING
# ============================================
print("\n[3/6] Preprocessing...")

# Quality control
sc.pp.calculate_qc_metrics(adata, percent_top=None, inplace=True)

# Filter
sc.pp.filter_cells(adata, min_genes=200)
sc.pp.filter_genes(adata, min_cells=3)

# Normalize
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

print(f"✅ After filtering: {adata.n_obs} cells, {adata.n_vars} genes")

# ============================================
# 5. DIMENSIONALITY REDUCTION
# ============================================
print("\n[4/6] Dimensionality reduction...")

# Scale data
sc.pp.scale(adata, max_value=10)

# PCA
sc.tl.pca(adata, n_comps=50)

# Neighbors
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)

# UMAP
sc.tl.umap(adata)

print("✅ PCA and UMAP computed")

# ============================================
# 6. VISUALIZATIONS
# ============================================
print("\n[5/6] Generating visualizations...")

# Create figure with subplots
fig = plt.figure(figsize=(20, 16))
fig.suptitle('Neurodevelopmental scRNA-seq Analysis', fontsize=24, fontweight='bold', y=0.98)

# 1. UMAP colored by stage
ax1 = plt.subplot2grid((3, 3), (0, 0), colspan=1)
sc.pl.umap(adata, color='stage', ax=ax1, show=False, title='UMAP by Stage', size=50)
ax1.set_title('UMAP by Developmental Stage', fontsize=14, fontweight='bold')

# 2. PCA
ax2 = plt.subplot2grid((3, 3), (0, 1), colspan=1)
sc.pl.pca(adata, color='stage', ax=ax2, show=False, title='PCA by Stage', size=50)
ax2.set_title('PCA by Developmental Stage', fontsize=14, fontweight='bold')

# 3. Stage distribution
ax3 = plt.subplot2grid((3, 3), (0, 2), colspan=1)
stage_counts = adata.obs['stage'].value_counts().sort_index()
colors = plt.cm.viridis(np.linspace(0, 1, len(stage_counts)))
bars = ax3.bar([f'GW{int(s)}' for s in stage_counts.index], stage_counts.values, color=colors, edgecolor='black', linewidth=1.5)
ax3.set_xlabel('Developmental Stage', fontsize=12)
ax3.set_ylabel('Number of Samples', fontsize=12)
ax3.set_title('Sample Distribution', fontsize=14, fontweight='bold')
ax3.tick_params(axis='x', rotation=45)

# 4. Gene detection
ax4 = plt.subplot2grid((3, 3), (1, 0), colspan=2)
stage_data = []
stage_labels = []
for stage in sorted(adata.obs['stage'].unique()):
    mask = adata.obs['stage'] == stage
    if mask.sum() > 0:
        stage_data.append(adata.obs[mask]['n_genes_by_counts'].values)
        stage_labels.append(f'GW{int(stage)}')

bp = ax4.boxplot(stage_data, labels=stage_labels, patch_artist=True)
for patch, color in zip(bp['boxes'], plt.cm.viridis(np.linspace(0, 1, len(stage_labels)))):
    patch.set_facecolor(color)
ax4.set_xlabel('Developmental Stage', fontsize=12)
ax4.set_ylabel('Genes Detected', fontsize=12)
ax4.set_title('Gene Detection Across Development', fontsize=14, fontweight='bold')
ax4.tick_params(axis='x', rotation=45)

# 5. Marker genes
ax5 = plt.subplot2grid((3, 3), (1, 2), colspan=1)

# Define key marker genes
marker_genes = {
    'Neural Progenitors': ['PAX6', 'SOX2', 'NES'],
    'Neurons': ['TBR1', 'NEUROD1', 'DCX'],
    'Glia': ['GFAP', 'S100B', 'AQP4'],
    'Enzymes': ['GAD1', 'GAD2', 'SLC17A7']
}

# Find present markers
present_markers = []
for category, genes in marker_genes.items():
    for gene in genes:
        if gene in adata.var_names:
            present_markers.append(gene)

if present_markers:
    # Calculate mean expression per stage
    stages = sorted(adata.obs['stage'].unique())
    marker_data = []
    for gene in present_markers[:6]:
        gene_expr = []
        for stage in stages:
            mask = adata.obs['stage'] == stage
            if mask.sum() > 0:
                expr = adata[mask, gene].X
                if hasattr(expr, 'toarray'):
                    expr = expr.toarray()
                gene_expr.append(np.mean(expr[:, 0]))
            else:
                gene_expr.append(0)
        marker_data.append(gene_expr)
    
    marker_data = np.array(marker_data)
    im = ax5.imshow(marker_data, cmap='RdYlBu_r', aspect='auto')
    ax5.set_xticks(range(len(stages)))
    ax5.set_xticklabels([f'GW{int(s)}' for s in stages], rotation=45)
    ax5.set_yticks(range(len(present_markers[:6])))
    ax5.set_yticklabels(present_markers[:6])
    ax5.set_title('Marker Gene Expression', fontsize=14, fontweight='bold')
    plt.colorbar(im, ax=ax5, fraction=0.046, pad=0.04)

# 6. Expression trajectories
ax6 = plt.subplot2grid((3, 3), (2, 0), colspan=3)

# Plot top marker genes
if present_markers:
    stages = sorted(adata.obs['stage'].unique())
    for i, gene in enumerate(present_markers[:6]):
        values = []
        for stage in stages:
            mask = adata.obs['stage'] == stage
            if mask.sum() > 0:
                expr = adata[mask, gene].X
                if hasattr(expr, 'toarray'):
                    expr = expr.toarray()
                values.append(np.mean(expr[:, 0]))
            else:
                values.append(0)
        
        # Plot with smooth line
        ax6.plot(stages, values, 'o-', linewidth=3, markersize=10, 
                label=gene, markerfacecolor='white', markeredgewidth=2)
    
    ax6.set_xlabel('Developmental Stage (GW)', fontsize=12)
    ax6.set_ylabel('Expression Level', fontsize=12)
    ax6.set_title('Gene Expression Trajectories', fontsize=14, fontweight='bold')
    ax6.legend(loc='best', framealpha=0.9)
    ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/comprehensive_dashboard.png', dpi=300, bbox_inches='tight')
plt.show()
print("✅ Dashboard saved: figures/comprehensive_dashboard.png")

# ============================================
# 7. INTERACTIVE VISUALIZATION (if plotly available)
# ============================================
print("\n[6/6] Creating interactive visualizations...")

try:
    import plotly.graph_objects as go
    import plotly.express as px
    
    # Create 3D PCA plot
    if 'X_pca' in adata.obsm:
        pca_coords = adata.obsm['X_pca'][:, :3]
        
        fig = go.Figure()
        
        stages = sorted(adata.obs['stage'].unique())
        colors = px.colors.qualitative.Set3
        
        for i, stage in enumerate(stages):
            mask = adata.obs['stage'] == stage
            if mask.sum() > 0:
                fig.add_trace(go.Scatter3d(
                    x=pca_coords[mask, 0],
                    y=pca_coords[mask, 1],
                    z=pca_coords[mask, 2],
                    mode='markers',
                    marker=dict(
                        size=12,
                        color=colors[i % len(colors)],
                        opacity=0.8,
                        line=dict(color='white', width=1)
                    ),
                    name=f'GW{int(stage)}',
                    text=[f'GW{int(s)}' for s in adata.obs[mask]['stage']]
                ))
        
        fig.update_layout(
            title=dict(
                text='🧠 3D Brain Development Trajectory',
                font=dict(size=24)
            ),
            scene=dict(
                xaxis_title='PC1',
                yaxis_title='PC2',
                zaxis_title='PC3',
                bgcolor='rgba(0,0,0,0.05)'
            ),
            hovermode='closest'
        )
        
        fig.write_html('figures/interactive_3d_brain.html')
        print("✅ Interactive 3D plot saved: figures/interactive_3d_brain.html")
    
except ImportError:
    print("⚠️ Plotly not installed - skipping interactive visualization")
except Exception as e:
    print(f"⚠️ Could not create interactive plot: {e}")

# ============================================
# 8. SAVE RESULTS
# ============================================
print("\nSaving processed data...")
adata.write('processed_data/neurodevelopment_processed.h5ad')

# Generate summary report
summary = f"""
==========================================================
🧠 NEURODEVELOPMENTAL SCRNA-SEQ ANALYSIS
==========================================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

DATASET STATISTICS:
- Samples: {adata.n_obs}
- Genes: {adata.n_vars}
- Stages: {sorted(adata.obs['stage'].unique())}
- Developmental Periods: {adata.obs['period'].unique()}

QUALITY METRICS:
- Mean genes per cell: {np.mean(adata.obs['n_genes_by_counts']):.0f}
- Median genes per cell: {np.median(adata.obs['n_genes_by_counts']):.0f}

OUTPUT FILES:
- Dashboard: figures/comprehensive_dashboard.png
- Interactive 3D: figures/interactive_3d_brain.html
- Processed data: processed_data/neurodevelopment_processed.h5ad

==========================================================
✅ ANALYSIS COMPLETE!
==========================================================
"""

print(summary)

with open('processed_data/analysis_summary.txt', 'w') as f:
    f.write(summary)

print("\n" + "="*80)
print("🎉 PIPELINE COMPLETE!")
print(f"📊 Check 'figures/' directory for all visualizations")
print("="*80)