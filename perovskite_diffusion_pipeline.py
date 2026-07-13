import os
import math
import random
import requests
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

DATA_URL = 'https://raw.githubusercontent.com/raz-zeevy/perovskite-miner/main/dataset/Perovskite_database_content_all_data.csv'
DATA_DIR = 'data'
DATA_FILE = os.path.join(DATA_DIR, 'Perovskite_database_content_all_data.csv')

SELECTED_COLUMNS = [
    'Perovskite_composition_short_form',
    'Perovskite_composition_a_ions',
    'Perovskite_composition_a_ions_coefficients',
    'Perovskite_composition_b_ions',
    'Perovskite_composition_b_ions_coefficients',
    'Perovskite_composition_c_ions',
    'Perovskite_composition_c_ions_coefficients',
    'Perovskite_band_gap',
    'Perovskite_composition_inorganic',
    'Perovskite_composition_leadfree',
]

IONIC_RADII = {
    'Cs': 1.88,
    'Rb': 1.72,
    'K': 1.64,
    'Na': 1.39,
    'MA': 2.70,
    'FA': 2.79,
    'NH4': 1.48,
    'GUA': 2.78,
    'EA': 2.68,
    'DMA': 2.72,
    'TMA': 2.79,
    'Pb': 1.19,
    'Sn': 1.18,
    'Ge': 0.73,
    'Bi': 1.03,
    'Sb': 0.90,
    'Ag': 1.15,
    'In': 0.94,
    'Cu': 0.73,
    'Zn': 0.74,
    'Mn': 0.83,
    'Fe': 0.78,
    'Ni': 0.69,
    'Co': 0.74,
    'Ti': 0.74,
    'Zr': 0.86,
    'Hf': 0.85,
    'Cr': 0.75,
    'V': 0.79,
    'Mo': 0.73,
    'W': 0.75,
    'Sc': 0.87,
    'Y': 0.90,
    'La': 1.03,
    'I': 2.20,
    'Br': 1.96,
    'Cl': 1.81,
    'S': 1.84,
    'Se': 1.98,
    'Te': 2.21,
}

ALLOWED_IONS = set(IONIC_RADII.keys())

DEVICE = torch.device('cpu')


def download_dataset() -> str:
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(DATA_FILE):
        print(f'Using existing dataset at {DATA_FILE}')
        return DATA_FILE

    print(f'Downloading dataset from {DATA_URL}')
    response = requests.get(DATA_URL, timeout=120)
    response.raise_for_status()
    with open(DATA_FILE, 'wb') as f:
        f.write(response.content)
    print(f'Downloaded {len(response.content)} bytes')
    return DATA_FILE


def parse_list(value: str) -> List[str]:
    if pd.isna(value):
        return []
    parts = [item.strip() for item in str(value).split(';') if item.strip()]
    clean = [item.replace('(', '').replace(')', '').replace('\xa0', '').strip() for item in parts]
    return clean


def parse_coeffs(value: str, count: int) -> List[float]:
    if pd.isna(value):
        return [1.0] * count
    parts = [item.strip() for item in str(value).split(';') if item.strip()]
    coeffs = []
    for item in parts:
        try:
            coeffs.append(float(item))
        except ValueError:
            coeffs.append(1.0)
    if len(coeffs) != count:
        coeffs = [1.0] * count
    return coeffs


def normalize_site(ions: List[str], coeffs: List[float], target_total: float) -> Optional[Dict[str, float]]:
    if len(ions) == 0 or len(coeffs) == 0 or len(ions) != len(coeffs):
        return None
    total = float(sum(coeffs))
    if total <= 0:
        return None
    norm = {ion: float(coeff) / total * target_total for ion, coeff in zip(ions, coeffs)}
    return norm


def build_vocabs(rows: List[Dict[str, List[str]]]) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
    a_species = set()
    b_species = set()
    x_species = set()
    for row in rows:
        a_species.update(row['a_ions'])
        b_species.update(row['b_ions'])
        x_species.update(row['c_ions'])
    return ({ion: i for i, ion in enumerate(sorted(a_species))},
            {ion: i for i, ion in enumerate(sorted(b_species))},
            {ion: i for i, ion in enumerate(sorted(x_species))})


def encode_composition(row: Dict[str, List[str]], a_vocab: Dict[str, int], b_vocab: Dict[str, int], x_vocab: Dict[str, int]) -> Optional[np.ndarray]:
    a_norm = normalize_site(row['a_ions'], row['a_coefs'], target_total=1.0)
    b_norm = normalize_site(row['b_ions'], row['b_coefs'], target_total=1.0)
    x_norm = normalize_site(row['c_ions'], row['c_coefs'], target_total=3.0)
    if a_norm is None or b_norm is None or x_norm is None:
        return None

    vec = np.zeros(len(a_vocab) + len(b_vocab) + len(x_vocab), dtype=np.float32)
    for ion, value in a_norm.items():
        if ion in a_vocab:
            vec[a_vocab[ion]] = value
    for ion, value in b_norm.items():
        if ion in b_vocab:
            vec[len(a_vocab) + b_vocab[ion]] = value
    for ion, value in x_norm.items():
        if ion in x_vocab:
            vec[len(a_vocab) + len(b_vocab) + x_vocab[ion]] = value
    if vec.sum() <= 0:
        return None
    return vec


def clean_formula_token(token: str) -> str:
    token = token.replace('(', '').replace(')', '').replace(' ', '').replace('\xa0', '')
    token = token.replace('MA', 'MA').replace('FA', 'FA').replace('NH4', 'NH4')
    return token


def load_perovskite_dataset(max_samples: int = 10000) -> Tuple[np.ndarray, Dict[str, int], Dict[str, int], Dict[str, int], pd.DataFrame]:
    file_path = download_dataset()
    df = pd.read_csv(file_path, usecols=SELECTED_COLUMNS, dtype=str)

    records = []
    for _, row in df.iterrows():
        a_ions = [clean_formula_token(x) for x in parse_list(row['Perovskite_composition_a_ions'])]
        b_ions = [clean_formula_token(x) for x in parse_list(row['Perovskite_composition_b_ions'])]
        c_ions = [clean_formula_token(x) for x in parse_list(row['Perovskite_composition_c_ions'])]
        if not a_ions or not b_ions or not c_ions:
            continue
        if any(ion not in ALLOWED_IONS for ion in a_ions + b_ions + c_ions):
            continue
        a_coefs = parse_coeffs(row['Perovskite_composition_a_ions_coefficients'], len(a_ions))
        b_coefs = parse_coeffs(row['Perovskite_composition_b_ions_coefficients'], len(b_ions))
        c_coefs = parse_coeffs(row['Perovskite_composition_c_ions_coefficients'], len(c_ions))
        if abs(sum(a_coefs) - 1.0) > 0.5 or abs(sum(b_coefs) - 1.0) > 0.5 or abs(sum(c_coefs) - 3.0) > 1.2:
            continue
        if any(len(ions) > 3 for ions in [a_ions, b_ions, c_ions]):
            continue
        if '|' in str(row['Perovskite_composition_short_form']):
            continue
        records.append({
            'a_ions': a_ions,
            'a_coefs': a_coefs,
            'b_ions': b_ions,
            'b_coefs': b_coefs,
            'c_ions': c_ions,
            'c_coefs': c_coefs,
            'formula': row['Perovskite_composition_short_form'],
            'band_gap': float(row['Perovskite_band_gap']) if pd.notna(row['Perovskite_band_gap']) and str(row['Perovskite_band_gap']).replace('.', '', 1).isdigit() else np.nan,
            'inorganic': row['Perovskite_composition_inorganic'],
            'leadfree': row['Perovskite_composition_leadfree'],
        })

    if len(records) == 0:
        raise RuntimeError('No valid perovskite records found in the dataset.')

    a_vocab, b_vocab, x_vocab = build_vocabs(records)
    vectors = []
    filtered_records = []
    for record in records:
        vec = encode_composition(record, a_vocab, b_vocab, x_vocab)
        if vec is None:
            continue
        vectors.append(vec)
        filtered_records.append(record)
        if len(vectors) >= max_samples:
            break

    if len(vectors) == 0:
        raise RuntimeError('No valid vector encodings could be created from the dataset.')

    print(f'Loaded {len(vectors)} valid perovskite compositions')
    print(f'A-site vocabulary size: {len(a_vocab)}, B-site: {len(b_vocab)}, X-site: {len(x_vocab)}')

    return np.vstack(vectors), a_vocab, b_vocab, x_vocab, pd.DataFrame(filtered_records)


class PerovskiteCompositionDataset(Dataset):
    def __init__(self, vectors: np.ndarray):
        self.vectors = torch.from_numpy(vectors).float()

    def __len__(self):
        return self.vectors.shape[0]

    def __getitem__(self, idx):
        return self.vectors[idx]


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.linear = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.linear(embedding)


class DiffusionModel(nn.Module):
    def __init__(self, dim: int, hidden: int = 256, time_emb_dim: int = 64):
        super().__init__()
        self.time_embedding = TimeEmbedding(time_emb_dim)
        self.net = nn.Sequential(
            nn.Linear(dim + time_emb_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embedding(t)
        x_and_t = torch.cat([x, t_emb], dim=-1)
        return self.net(x_and_t)


class GaussianDiffusion:
    def __init__(self, model: nn.Module, timesteps: int = 50):
        self.model = model
        self.timesteps = timesteps
        self.betas = torch.linspace(0.0001, 0.02, timesteps, device=DEVICE)
        self.alphas = 1.0 - self.betas
        self.alpha_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alpha_cumprod_prev = torch.cat([torch.tensor([1.0], device=DEVICE), self.alpha_cumprod[:-1]])
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alpha_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alpha_cumprod)
        self.posterior_variance = self.betas * (1.0 - self.alpha_cumprod_prev) / (1.0 - self.alpha_cumprod)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1)
        return sqrt_alpha_cumprod_t * x_start + sqrt_one_minus_alpha_cumprod_t * noise

    def p_losses(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        predicted_noise = self.model(x_noisy, t)
        return nn.functional.mse_loss(predicted_noise, noise)

    def sample(self, batch_size: int, dim: int) -> torch.Tensor:
        x = torch.randn((batch_size, dim), device=DEVICE)
        for i in reversed(range(self.timesteps)):
            t = torch.full((batch_size,), i, device=DEVICE, dtype=torch.long)
            predicted_noise = self.model(x, t)
            beta_t = self.betas[t].reshape(-1, 1)
            alpha_t = self.alphas[t].reshape(-1, 1)
            alpha_cumprod_t = self.alpha_cumprod[t].reshape(-1, 1)
            sqrt_recip_alpha_t = torch.sqrt(1.0 / alpha_t)
            x = sqrt_recip_alpha_t * (x - ((1 - alpha_t) / torch.sqrt(1.0 - alpha_cumprod_t)) * predicted_noise)
            if i > 0:
                noise = torch.randn_like(x)
                sigma_t = torch.sqrt(beta_t)
                x = x + sigma_t * noise
        return x


def decode_to_formula(vector: np.ndarray, a_vocab: Dict[str, int], b_vocab: Dict[str, int], x_vocab: Dict[str, int]) -> str:
    a_vec = vector[:len(a_vocab)]
    b_vec = vector[len(a_vocab):len(a_vocab) + len(b_vocab)]
    x_vec = vector[len(a_vocab) + len(b_vocab):]

    def decode_site(values: np.ndarray, vocab: Dict[str, int], total: float) -> str:
        weights = np.clip(values, a_min=0.0, a_max=None)
        if weights.sum() <= 0:
            return ''
        selected_idx = np.where(weights > 1e-3)[0]
        if len(selected_idx) == 0:
            selected_idx = [int(np.argmax(weights))]
        selected = [(list(vocab.keys())[i], float(weights[i])) for i in selected_idx]
        selected.sort(key=lambda x: x[1], reverse=True)
        if len(selected) > 3:
            selected = selected[:3]
        total_weight = sum(weight for _, weight in selected)
        normalized = [(ion, weight / total_weight * total) for ion, weight in selected]
        formula = ''.join(f'{ion}{round(coeff, 3) if coeff != int(coeff) else int(coeff)}' for ion, coeff in normalized)
        return formula

    a_formula = decode_site(a_vec, a_vocab, 1.0)
    b_formula = decode_site(b_vec, b_vocab, 1.0)
    x_formula = decode_site(x_vec, x_vocab, 3.0)
    return a_formula + b_formula + x_formula


def parse_formula_tokens(formula: str) -> List[Tuple[str, float]]:
    known = sorted(IONIC_RADII.keys(), key=len, reverse=True)
    tokens: List[Tuple[str, float]] = []
    idx = 0
    while idx < len(formula):
        match = None
        for sym in known:
            if formula.startswith(sym, idx):
                match = sym
                break
        if match is None:
            idx += 1
            continue
        idx += len(match)
        coeff = ''
        while idx < len(formula) and (formula[idx].isdigit() or formula[idx] == '.'):
            coeff += formula[idx]
            idx += 1
        amount = float(coeff) if coeff else 1.0
        tokens.append((match, amount))
    return tokens


def split_formula_sites(tokens: List[Tuple[str, float]]) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]], List[Tuple[str, float]]]:
    a_site: List[Tuple[str, float]] = []
    b_site: List[Tuple[str, float]] = []
    x_site: List[Tuple[str, float]] = []
    remaining = [1.0, 1.0, 3.0]

    for token, amount in tokens:
        if remaining[0] > 1e-3:
            take = min(amount, remaining[0])
            a_site.append((token, take))
            amount -= take
            remaining[0] -= take
        if amount > 1e-6 and remaining[1] > 1e-3:
            take = min(amount, remaining[1])
            b_site.append((token, take))
            amount -= take
            remaining[1] -= take
        if amount > 1e-6 and remaining[2] > 1e-3:
            take = min(amount, remaining[2])
            x_site.append((token, take))
            amount -= take
            remaining[2] -= take
    return a_site, b_site, x_site


def weighted_average(site: List[Tuple[str, float]], property_map: Dict[str, float]) -> Optional[float]:
    if not site:
        return None
    total = sum(weight for _, weight in site)
    if total == 0:
        return None
    return sum(property_map.get(token, 0.0) * weight for token, weight in site) / total


electronegativities = {
    'Cs': 0.79,
    'Rb': 0.82,
    'K': 0.82,
    'Na': 0.93,
    'MA': 0.9,
    'FA': 0.8,
    'NH4': 0.85,
    'GUA': 0.9,
    'EA': 0.9,
    'DMA': 0.9,
    'TMA': 0.9,
    'Pb': 2.33,
    'Sn': 1.96,
    'Ge': 2.01,
    'Bi': 2.02,
    'Sb': 2.05,
    'Ag': 1.93,
    'In': 1.78,
    'Cu': 1.90,
    'Zn': 1.65,
    'Mn': 1.55,
    'Fe': 1.83,
    'Ni': 1.91,
    'Co': 1.88,
    'Ti': 1.54,
    'Zr': 1.33,
    'Hf': 1.3,
    'Cr': 1.66,
    'V': 1.63,
    'Mo': 2.16,
    'W': 2.36,
    'Sc': 1.36,
    'Y': 1.22,
    'La': 1.10,
    'I': 2.66,
    'Br': 2.96,
    'Cl': 3.16,
    'S': 2.58,
    'Se': 2.55,
    'Te': 2.1,
}

ELEMENT_COST = {
    'Cs': 1.0,
    'Rb': 1.8,
    'K': 0.6,
    'Na': 0.3,
    'MA': 1.0,
    'FA': 1.0,
    'NH4': 0.5,
    'GUA': 1.3,
    'EA': 0.9,
    'DMA': 0.9,
    'TMA': 0.9,
    'Pb': 1.2,
    'Sn': 0.9,
    'Ge': 4.0,
    'Bi': 1.5,
    'Sb': 2.0,
    'Ag': 3.5,
    'In': 5.0,
    'Cu': 0.8,
    'Zn': 0.5,
    'Mn': 0.4,
    'Fe': 0.2,
    'Ni': 0.7,
    'Co': 0.8,
    'Ti': 0.4,
    'Zr': 1.6,
    'Hf': 4.5,
    'Cr': 0.9,
    'V': 1.2,
    'Mo': 1.6,
    'W': 2.0,
    'Sc': 9.0,
    'Y': 8.0,
    'La': 3.5,
    'I': 0.9,
    'Br': 1.0,
    'Cl': 0.4,
    'S': 0.3,
    'Se': 1.2,
    'Te': 3.5,
}

TOXICITY_PENALTY = {
    'Pb': 1.4,
    'Bi': 1.2,
    'Sb': 1.2,
    'In': 1.1,
    'Ag': 1.1,
    'Sn': 1.0,
    'Cu': 1.0,
    'Zn': 1.0,
    'Mn': 1.0,
    'Fe': 1.0,
    'Ni': 1.0,
    'Co': 1.0,
    'Ti': 1.0,
    'Zr': 1.0,
    'Hf': 1.0,
    'Cr': 1.0,
    'V': 1.0,
    'Mo': 1.0,
    'W': 1.0,
    'Sc': 1.0,
    'Y': 1.0,
    'La': 1.0,
    'I': 1.0,
    'Br': 1.0,
    'Cl': 1.0,
    'S': 1.0,
    'Se': 1.0,
    'Te': 1.0,
}

DEFAULT_COST = 2.0
DEFAULT_TOXICITY = 1.0


def tolerance_factor(formula: str) -> Optional[float]:
    tokens = parse_formula_tokens(formula)
    if len(tokens) < 3:
        return None
    a_site, b_site, x_site = split_formula_sites(tokens)
    if not a_site or not b_site or not x_site:
        return None
    a_ion = a_site[0][0]
    b_ion = b_site[0][0]
    x_ion = x_site[0][0]
    ra = IONIC_RADII.get(a_ion)
    rb = IONIC_RADII.get(b_ion)
    rx = IONIC_RADII.get(x_ion)
    if ra is None or rb is None or rx is None:
        return None
    return (ra + rx) / (math.sqrt(2) * (rb + rx))


def binding_energy_proxy(formula: str) -> Optional[float]:
    tokens = parse_formula_tokens(formula)
    if len(tokens) < 3:
        return None
    a_site, b_site, x_site = split_formula_sites(tokens)
    if not a_site or not b_site or not x_site:
        return None
    en_b = weighted_average(b_site, electronegativities)
    en_x = weighted_average(x_site, electronegativities)
    ra = weighted_average(a_site, IONIC_RADII)
    rb = weighted_average(b_site, IONIC_RADII)
    rx = weighted_average(x_site, IONIC_RADII)
    if None in (en_b, en_x, ra, rb, rx) or rb <= 0 or rx <= 0:
        return None
    delta_en = abs(en_b - en_x)
    avg_en = (en_b + en_x) / 2.0
    size_factor = (1.0 / rb + 1.0 / rx)
    radius_penalty = 1.0 + abs(ra - rx) / max(ra, rx, 1e-3)
    return delta_en * avg_en * size_factor / radius_penalty


def cost_effective_score(formula: str) -> Optional[float]:
    tokens = parse_formula_tokens(formula)
    if len(tokens) < 3:
        return None
    total_cost = sum(ELEMENT_COST.get(token, DEFAULT_COST) * amount for token, amount in tokens)
    toxicity = 1.0
    for token, _ in tokens:
        toxicity *= TOXICITY_PENALTY.get(token, DEFAULT_TOXICITY)
    if total_cost <= 0:
        return None
    return 1.0 / (total_cost * toxicity)


def sample_candidates(diffusion: GaussianDiffusion, dim: int, total: int, batch_size: int, a_vocab: Dict[str, int], b_vocab: Dict[str, int], x_vocab: Dict[str, int]) -> List[str]:
    formulas: List[str] = []
    generated = 0
    while generated < total:
        count = min(batch_size, total - generated)
        samples = diffusion.sample(batch_size=count, dim=dim).detach().cpu().numpy()
        formulas.extend([decode_to_formula(sample, a_vocab, b_vocab, x_vocab) for sample in samples])
        generated += count
        print(f'  generated {generated}/{total} raw formulas', end='\r')
    print()
    return formulas


def rank_and_screen(formulas: List[str], top_n: int = 1000) -> pd.DataFrame:
    unique = sorted(set(formulas))
    candidates = []
    for formula in unique:
        tol = tolerance_factor(formula)
        if tol is None or not (0.78 <= tol <= 1.05):
            continue
        binding = binding_energy_proxy(formula)
        cost_score = cost_effective_score(formula)
        if binding is None or cost_score is None:
            continue
        final_score = binding * cost_score
        candidates.append({
            'formula': formula,
            'tolerance_factor': round(tol, 4),
            'binding_score': round(binding, 4),
            'cost_score': round(cost_score, 6),
            'final_score': round(final_score, 6),
        })
    if not candidates:
        return pd.DataFrame(columns=['formula', 'tolerance_factor', 'binding_score', 'cost_score', 'final_score'])
    candidates.sort(key=lambda row: row['final_score'], reverse=True)
    return pd.DataFrame(candidates[:top_n])


def train_diffusion(vectors: np.ndarray, epochs: int = 30, batch_size: int = 128) -> Tuple[DiffusionModel, GaussianDiffusion]:
    dataset = PerovskiteCompositionDataset(vectors)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    model = DiffusionModel(dim=vectors.shape[1]).to(DEVICE)
    diffusion = GaussianDiffusion(model, timesteps=50)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in loader:
            batch = batch.to(DEVICE)
            t = torch.randint(0, diffusion.timesteps, (batch.size(0),), device=DEVICE).long()
            loss = diffusion.p_losses(batch, t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch.size(0)
        avg_loss = epoch_loss / len(dataset)
        print(f'Epoch {epoch+1}/{epochs}  avg_loss={avg_loss:.5f}')
    return model, diffusion


def main():
    global a_vocab, b_vocab, x_vocab
    vectors, a_vocab, b_vocab, x_vocab, metadata = load_perovskite_dataset(max_samples=8000)
    model, diffusion = train_diffusion(vectors, epochs=30, batch_size=128)

    total_generate = 50000
    print(f'Generating {total_generate} raw candidate formulas...')
    raw_formulas = sample_candidates(diffusion, dim=vectors.shape[1], total=total_generate, batch_size=512, a_vocab=a_vocab, b_vocab=b_vocab, x_vocab=x_vocab)
    print(f'Generated {len(raw_formulas)} raw formulas before deduplication')

    raw_df = pd.DataFrame({'formula': raw_formulas})
    raw_df['formula'] = raw_df['formula'].astype(str)
    raw_df = raw_df[raw_df['formula'] != '']
    raw_df.drop_duplicates(subset=['formula'], inplace=True)
    raw_out = 'generated_perovskite_candidates_raw.csv'
    raw_df.to_csv(raw_out, index=False)
    print(f'Saved {len(raw_df)} unique raw formulas to {raw_out}')

    screened_df = rank_and_screen(raw_df['formula'].tolist(), top_n=1200)
    final_out = 'generated_perovskite_candidates_screened.csv'
    screened_df.to_csv(final_out, index=False)
    print(f'Saved {len(screened_df)} screened candidates to {final_out}')
    print(screened_df.head(50).to_string(index=False))


if __name__ == '__main__':
    main()
