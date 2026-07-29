from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd


def _read_csv2_char(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep=';',
        skiprows=3,
        dtype=str,
        encoding='utf-8',
    )


def _to_numeric_series(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace('.', '', regex=False)
        .str.replace(',', '.', regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors='coerce').fillna(0.0)


def _clean_ibge_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df['Ano'].astype(str).str.strip() != '']
    df = df.replace({'-': '0', '...': '0'})

    num_cols = df.columns[2:]
    for col in num_cols:
        df[col] = _to_numeric_series(df[col])

    return df


def _make_key(df: pd.DataFrame) -> pd.Series:
    return df['Cód.'].astype(str) + '.' + df['Ano'].astype(str)


def _extract_coduf(cod_col: pd.Series) -> pd.Series:
    return cod_col.astype(str).str[:2].str.zfill(2)


def _extract_uf(municipio_col: pd.Series) -> pd.Series:
    txt = municipio_col.astype(str)
    return txt.str[-2:]


def calc_cf_fds_estadual(input_dir: str, output_prefix: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    input_path = Path(input_dir)

    # 1) Leitura e preparo das tabelas base
    t1613 = _clean_ibge_table(_read_csv2_char(input_path / 'tabela_1613.csv'))
    t1613['coduf'] = _extract_coduf(t1613['Cód.'])
    t1613['UF'] = _extract_uf(t1613['Município'])

    drop_1613 = {
        'Borracha (látex líquido)',
        'Café (em grão) Arábica',
        'Café (em grão) Canephora',
        'Caju',
        'Total',
    }
    t1613 = t1613[[c for c in t1613.columns if c not in drop_1613]].copy()
    t1613 = t1613.sort_values(['Município', 'Ano']).copy()
    t1613['_key'] = _make_key(t1613)

    t1612 = _clean_ibge_table(_read_csv2_char(input_path / 'tabela_1612.csv'))
    t1612['coduf'] = _extract_coduf(t1612['Cód.'])
    t1612['UF'] = _extract_uf(t1612['Município'])

    drop_1612 = {'Alfafa fenada', 'Cana para forragem', 'Total'}
    t1612 = t1612[[c for c in t1612.columns if c not in drop_1612]].copy()
    t1612 = t1612.sort_values(['Município', 'Ano']).copy()
    t1612['_key'] = _make_key(t1612)

    t839 = _clean_ibge_table(_read_csv2_char(input_path / 'tabela_839.csv'))
    t1000 = _clean_ibge_table(_read_csv2_char(input_path / 'tabela_1000.csv'))
    t1001 = _clean_ibge_table(_read_csv2_char(input_path / 'tabela_1001.csv'))
    t1002 = _clean_ibge_table(_read_csv2_char(input_path / 'tabela_1002.csv'))

    # 2) Frações de primeira safra
    t839['FPS'] = (t839['Milho (em grão) - 1ª safra'] / t839['Total']).where(t839['Total'] != 0, 1.0)
    t839['FPS_ibge'] = t839['FPS']
    mask_ajuste = _extract_coduf(t839['Cód.']).isin({'14', '16', *[str(x) for x in range(21, 30)]})
    t839.loc[mask_ajuste & (t839['Milho (em grão) - 1ª safra'] == 0), 'FPS'] = 1.0
    t839['_key'] = _make_key(t839)

    t1000['FPS'] = (t1000['Amendoim (em casca) - 1ª safra'] / t1000['Total']).where(t1000['Total'] != 0, 1.0)
    t1000['FPS_ibge'] = t1000['FPS']
    mask_ajuste = _extract_coduf(t1000['Cód.']).isin({'14', '16', *[str(x) for x in range(21, 30)]})
    t1000.loc[mask_ajuste & (t1000['Amendoim (em casca) - 1ª safra'] == 0), 'FPS'] = 1.0
    t1000['_key'] = _make_key(t1000)

    t1001['FPS'] = (t1001['Batata-inglesa - 1ª safra'] / t1001['Total']).where(t1001['Total'] != 0, 1.0)
    t1001['FPS_ibge'] = t1001['FPS']
    mask_ajuste = _extract_coduf(t1001['Cód.']).isin({'14', '16', *[str(x) for x in range(21, 30)]})
    t1001.loc[mask_ajuste & (t1001['Batata-inglesa - 1ª safra'] == 0), 'FPS'] = 1.0
    t1001['_key'] = _make_key(t1001)

    t1002['FPS'] = (t1002['Feijão (em grão) - 1ª safra'] / t1002['Total']).where(t1002['Total'] != 0, 1.0)
    t1002['FPS_ibge'] = t1002['FPS']
    mask_ajuste = _extract_coduf(t1002['Cód.']).isin({'14', '16', *[str(x) for x in range(21, 30)]})
    t1002.loc[mask_ajuste & (t1002['Feijão (em grão) - 1ª safra'] == 0), 'FPS'] = 1.0
    t1002['_key'] = _make_key(t1002)

    # 3) Construção primeira safra (PS) - IBGE e Ajustado
    t1612_ps = t1612.copy()
    t1612_ps_ibge = t1612.copy()
    t1612_ps = t1612_ps.set_index('_key', drop=False)
    t1612_ps_ibge = t1612_ps_ibge.set_index('_key', drop=False)

    def apply_fraction(base_df: pd.DataFrame, frac_df: pd.DataFrame, crop_col: str, fps_col: str) -> None:
        temp = frac_df[['_key', fps_col]].drop_duplicates('_key', keep='last')
        temp = temp.set_index('_key')
        idx = base_df.index.intersection(temp.index)
        base_df.loc[idx, crop_col] = base_df.loc[idx, crop_col] * temp.loc[idx, fps_col]

    apply_fraction(t1612_ps_ibge, t839, 'Milho (em grão)', 'FPS_ibge')
    apply_fraction(t1612_ps_ibge, t1000, 'Amendoim (em casca)', 'FPS_ibge')
    apply_fraction(t1612_ps_ibge, t1001, 'Batata-inglesa', 'FPS_ibge')
    apply_fraction(t1612_ps_ibge, t1002, 'Feijão (em grão)', 'FPS_ibge')

    apply_fraction(t1612_ps, t839, 'Milho (em grão)', 'FPS')
    apply_fraction(t1612_ps, t1000, 'Amendoim (em casca)', 'FPS')
    apply_fraction(t1612_ps, t1001, 'Batata-inglesa', 'FPS')
    apply_fraction(t1612_ps, t1002, 'Feijão (em grão)', 'FPS')

    # Ajustes de cultura para cenário ajustado
    algodao = 'Algodão herbáceo (em caroço)'
    t1612_ps.loc[t1612_ps['coduf'] == '51', algodao] = 0.17 * t1612_ps.loc[t1612_ps['coduf'] == '51', algodao]
    t1612_ps.loc[t1612_ps['coduf'] == '50', algodao] = 0.79 * t1612_ps.loc[t1612_ps['coduf'] == '50', algodao]
    valid_ufs = {'17', '50', '51', *[str(x) for x in range(21, 30)]}
    t1612_ps.loc[~t1612_ps['coduf'].isin(valid_ufs), algodao] = 0.0

    inverno = {
        'Aveia (em grão)',
        'Centeio (em grão)',
        'Cevada (em grão)',
        'Linho (semente)',
        'Trigo (em grão)',
        'Triticale (em grão)',
        'Sorgo (em grão)',
        'Girassol (em grão)',
    }
    inverno_cols = [c for c in t1612_ps.columns if c in inverno]
    if inverno_cols:
        t1612_ps[inverno_cols] = 0.0

    # 4) Segunda safra (SS)
    t1612_ss = t1612.set_index('_key', drop=False).copy()
    t1612_ss_ibge = t1612.set_index('_key', drop=False).copy()

    protected_cols = {'Cód.', 'Município', 'coduf', 'UF', 'Ano', '_key'}
    numeric_cols_1612 = [c for c in t1612_ss.columns if c not in protected_cols]
    t1612_ss[numeric_cols_1612] = t1612_ss[numeric_cols_1612] - t1612_ps[numeric_cols_1612]
    t1612_ss_ibge[numeric_cols_1612] = t1612_ss_ibge[numeric_cols_1612] - t1612_ps_ibge[numeric_cols_1612]

    # 5) Totais por município
    t1613 = t1613.set_index('_key', drop=False)
    protected_cols_1613 = {'Cód.', 'Município', 'coduf', 'UF', 'Ano', '_key'}
    numeric_cols_1613 = [c for c in t1613.columns if c not in protected_cols_1613]

    t1613['Perm_tot'] = t1613[numeric_cols_1613].sum(axis=1)
    t1612_ps['Temp_PS_tot'] = t1612_ps[numeric_cols_1612].sum(axis=1)
    t1612_ss['Temp_SS_tot'] = t1612_ss[numeric_cols_1612].sum(axis=1)
    t1612_ps_ibge['Temp_PS_tot'] = t1612_ps_ibge[numeric_cols_1612].sum(axis=1)
    t1612_ss_ibge['Temp_SS_tot'] = t1612_ss_ibge[numeric_cols_1612].sum(axis=1)

    # 6) Consolidação estadual
    def consolidate_state(temp_ps_df: pd.DataFrame, temp_ss_df: pd.DataFrame, perm_df: pd.DataFrame) -> pd.DataFrame:
        a = (
            temp_ps_df.groupby(['coduf', 'UF', 'Ano'], as_index=False)['Temp_PS_tot']
            .sum()
        )
        b = (
            temp_ss_df.groupby(['coduf', 'UF', 'Ano'], as_index=False)['Temp_SS_tot']
            .sum()
        )
        c = (
            perm_df.groupby(['coduf', 'UF', 'Ano'], as_index=False)['Perm_tot']
            .sum()
        )

        out = a.merge(b, on=['coduf', 'UF', 'Ano'], how='outer').merge(
            c, on=['coduf', 'UF', 'Ano'], how='outer'
        )
        out = out.fillna(0.0)

        out['Lavoura_PS'] = out['Temp_PS_tot'] + out['Perm_tot']
        out['Lavoura_SS'] = out['Temp_SS_tot']
        out['Lavoura_TOT'] = out['Lavoura_PS'] + out['Lavoura_SS']
        out['CF'] = (out['Lavoura_TOT'] / out['Lavoura_PS']).where(out['Lavoura_PS'] != 0)
        out['FDS'] = out['CF'] - 1

        out['Ano'] = pd.to_numeric(out['Ano'], errors='coerce')
        out = out.sort_values(['Ano', 'coduf']).reset_index(drop=True)
        return out

    uf_ajustado = consolidate_state(t1612_ps, t1612_ss, t1613)
    uf_ibge = consolidate_state(t1612_ps_ibge, t1612_ss_ibge, t1613)

    if output_prefix is not None:
        output_prefix_path = Path(output_prefix)
        output_prefix_path.parent.mkdir(parents=True, exist_ok=True)
        uf_ajustado.to_csv(f'{output_prefix}_estadual_ajustado.csv', sep=';', index=False)
        uf_ibge.to_csv(f'{output_prefix}_estadual_ibge.csv', sep=';', index=False)

    return {
        'estadual_ajustado': uf_ajustado,
        'estadual_ibge': uf_ibge,
    }


if __name__ == '__main__':
    result = calc_cf_fds_estadual(
        input_dir='indicador_CF_FDS_plantada_09092024/inputs',
        output_prefix='indicador_CF_FDS_plantada_09092024/outputs/cf_fds',
    )
    print(result['estadual_ajustado'].head())
