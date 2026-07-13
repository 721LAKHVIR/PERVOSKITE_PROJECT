import os
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from perovskite_diffusion_pipeline import (
    load_perovskite_dataset,
    PerovskiteCompositionDataset,
    DiffusionModel,
    GaussianDiffusion,
    DEVICE,
)

SCREENED_CSV = 'generated_perovskite_candidates_screened.csv'
HTML_OUT = 'generated_perovskite_candidates_screened.html'
MD_PREVIEW = 'generated_perovskite_candidates_screened_preview.md'
LOSS_CSV = 'training_loss.csv'
PLOT_PNG = 'training_loss.png'


def train_with_history(vectors, epochs=30, batch_size=128, val_fraction=0.2):
    dataset = PerovskiteCompositionDataset(vectors)
    total = len(dataset)
    val_len = int(total * val_fraction)
    train_len = total - val_len
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_len, val_len])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = DiffusionModel(dim=vectors.shape[1]).to(DEVICE)
    diffusion = GaussianDiffusion(model, timesteps=50)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    history = {'train_loss': [], 'val_loss': []}
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            t = torch.randint(0, diffusion.timesteps, (batch.size(0),), device=DEVICE).long()
            loss = diffusion.p_losses(batch, t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch.size(0)
        avg_train = train_loss / train_len

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(DEVICE)
                t = torch.randint(0, diffusion.timesteps, (batch.size(0),), device=DEVICE).long()
                loss = diffusion.p_losses(batch, t)
                val_loss += loss.item() * batch.size(0)
        avg_val = val_loss / val_len if val_len > 0 else float('nan')

        history['train_loss'].append(avg_train)
        history['val_loss'].append(avg_val)
        print(f'Epoch {epoch+1}/{epochs}: train_loss={avg_train:.5f}, val_loss={avg_val:.5f}')
    return history


def save_training_plot(loss_history):
    df = pd.DataFrame({
        'epoch': range(1, len(loss_history['train_loss']) + 1),
        'train_loss': loss_history['train_loss'],
        'val_loss': loss_history['val_loss'],
    })
    df.to_csv(LOSS_CSV, index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(df['epoch'], df['train_loss'], marker='o', color='#1f77b4', label='Train Loss')
    plt.plot(df['epoch'], df['val_loss'], marker='o', color='#ff7f0e', label='Validation Loss')
    plt.title('Training and Validation Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(PLOT_PNG, dpi=200)
    plt.close()
    print(f'Saved training plot to {PLOT_PNG}')


def render_screened_html():
    df = pd.read_csv(SCREENED_CSV)
    html = df.to_html(index=False, classes='table table-striped', border=0, justify='center')
    html_full = f"""
<!DOCTYPE html>
<html lang=\"en\">
<head>
<meta charset=\"UTF-8\">
<title>Screened Perovskite Candidates</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 24px; background: #f9f9fb; color: #111; }}
h1 {{ color: #2c3e50; }}
.table {{ width: 100%; border-collapse: collapse; margin-top: 16px; }}
.table th, .table td {{ border: 1px solid #ddd; padding: 10px; text-align: left; }}
.table th {{ background: #2c3e50; color: white; position: sticky; top: 0; }}
.table tr:nth-child(even) {{ background: #f2f2f2; }}
.table tr:hover {{ background: #e5f1ff; }}
.container {{ max-width: 1400px; margin: auto; background: white; padding: 24px; box-shadow: 0 8px 24px rgba(0,0,0,0.08); }}
</style>
</head>
<body>
<div class=\"container\">
<h1>Screened Perovskite Candidates</h1>
<p>Total candidates: {len(df)}</p>
{html}
</div>
</body>
</html>
"""
    with open(HTML_OUT, 'w', encoding='utf-8') as f:
        f.write(html_full)
    print(f'Saved HTML table to {HTML_OUT}')


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    rows = df.values.tolist()
    header_line = '| ' + ' | '.join(headers) + ' |'
    separator_line = '| ' + ' | '.join(['---'] * len(headers)) + ' |'
    row_lines = ['| ' + ' | '.join(str(item) for item in row) + ' |' for row in rows]
    return '\n'.join([header_line, separator_line] + row_lines)


def render_md_preview():
    df = pd.read_csv(SCREENED_CSV)
    preview = df.head(50)
    lines = [
        '# Screened Perovskite Candidate Preview',
        '',
        f'Total candidates: {len(df)}',
        '',
        'The full candidate list is available in `generated_perovskite_candidates_screened.html` and `generated_perovskite_candidates_screened.csv`.',
        '',
        dataframe_to_markdown(preview),
    ]
    with open(MD_PREVIEW, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'Saved markdown preview to {MD_PREVIEW}')


def main():
    vectors, a_vocab, b_vocab, x_vocab, metadata = load_perovskite_dataset(max_samples=8000)
    loss_history = train_with_history(vectors, epochs=30, batch_size=128)
    save_training_plot(loss_history)
    render_screened_html()
    render_md_preview()


if __name__ == '__main__':
    main()
