import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
 
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.exceptions import UndefinedMetricWarning
import warnings
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings(
    "ignore",
    category=UndefinedMetricWarning
)

def plot_corr_matrix(df_numeric):

    correlation_matrix = df_numeric.corr()
    plt.figure(figsize=(16, 14))
    sns.heatmap(correlation_matrix, 
                annot=True, 
                fmt='.2f',  
                cmap='coolwarm', 
                center=0, 
                square=True, 
                linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    
    plt.title('Correlation Matrix - Produtividade Porto Dataset', fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

def plot_corr_matrix_produtividade(correlation_matrix):
    corr_with_target = correlation_matrix['produtividade_real'].sort_values(ascending=False)
    corr_with_target = corr_with_target.drop('produtividade_real')
    
    plt.figure(figsize=(10, 12))
    
    colors = ['#d73027' if x > 0 else '#4575b4' for x in corr_with_target.values]
    
    bars = plt.barh(range(len(corr_with_target)), corr_with_target.values, 
                    color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    
    plt.yticks(range(len(corr_with_target)), corr_with_target.index, fontsize=10)
    plt.xlabel('Correlação com produtividade_real', fontsize=12, fontweight='bold')
    plt.title('Correlações com produtividade_real (ordenadas)', fontsize=14, fontweight='bold', pad=20)
    plt.axvline(x=0, color='black', linewidth=1, linestyle='-', alpha=0.5)
    plt.grid(axis='x', alpha=0.3, linestyle='--')
    
    for i, (bar, value) in enumerate(zip(bars, corr_with_target.values)):
        if value >= 0:
            plt.text(value + 0.02, i, f'{value:.3f}', va='center', ha='left', 
                    fontsize=9, fontweight='bold')
        else:
            plt.text(value - 0.02, i, f'{value:.3f}', va='center', ha='right', 
                    fontsize=9, fontweight='bold')
    
    for i in range(len(corr_with_target)):
        plt.axhline(y=i, color='gray', linewidth=0.5, alpha=0.2, linestyle=':')
    
    plt.tight_layout()
    plt.show()

def plot_saz(terminal, df, horizonte=1):
    """
    Plota a sazonalidade da produção por terminal e dia da semana.
    
    Parâmetros:
    -----------
    terminal : str ou list
        Código do terminal a ser filtrado (ex: 'T01') ou lista de terminais (ex: ['T01', 'T02', 'T11'])
    df : pd.DataFrame
        DataFrame com as colunas: date, terminal, produtividade_real
    
    Retorna:
    --------
    sazonalidade : pd.DataFrame
        DataFrame com a média de produtividade por dia da semana
    """
    
    if isinstance(terminal, str):
        terminais = [terminal]
        titulo_sufixo = f"Terminal {terminal}"
    elif isinstance(terminal, list):
        terminais = terminal
        if len(terminais) == 1:
            titulo_sufixo = f"Terminal {terminais[0]}"
        else:
            titulo_sufixo = "Múltiplos Terminais"
    else:
        raise ValueError("O parâmetro 'terminal' deve ser uma string ou uma lista de strings")
    
    df_filtered = df[df['terminal'].isin(terminais)].copy()
    df_filtered = df_filtered[df_filtered['horizonte']==horizonte].copy()

    
    if df_filtered.empty:
        print(f"Atenção: Nenhum dado encontrado para o(s) terminal(is) {terminais}")
        return None
    
    df_filtered['date'] = pd.to_datetime(df_filtered['date'])
    df_filtered['dia_semana'] = df_filtered['date'].dt.day_name()
    df_filtered['dia_semana_num'] = df_filtered['date'].dt.dayofweek
    
    dias_pt = {
        'Monday': 'Segunda',
        'Tuesday': 'Terça',
        'Wednesday': 'Quarta',
        'Thursday': 'Quinta',
        'Friday': 'Sexta',
        'Saturday': 'Sábado',
        'Sunday': 'Domingo'
    }
    df_filtered['dia_semana_pt'] = df_filtered['dia_semana'].map(dias_pt)
    
    ordem_dias = ['Segunda', 'Terça', 'Quarta', 'Quinta', 'Sexta', 'Sábado', 'Domingo']
    
    sazonalidade = df_filtered.groupby(['terminal', 'dia_semana_pt'])['produtividade_real'].mean().reset_index()
    
    plt.figure(figsize=(14, 8))
    sns.set_style("whitegrid")
    
    colors = plt.cm.Set2(range(len(terminais)))
    
    for idx, term in enumerate(terminais):
        terminal_data = sazonalidade[sazonalidade['terminal'] == term].copy()
        
        if terminal_data.empty:
            print(f"Aviso: Nenhum dado encontrado para o terminal {term}")
            continue
        
        terminal_data['ordem'] = terminal_data['dia_semana_pt'].map({dia: i for i, dia in enumerate(ordem_dias)})
        terminal_data = terminal_data.sort_values('ordem')
        
        plt.plot(terminal_data['dia_semana_pt'], 
                 terminal_data['produtividade_real'],
                 marker='o', 
                 linewidth=2.5,
                 markersize=10,
                 label=term,
                 color=colors[idx])
    
    plt.xlabel('Dia da Semana', fontsize=14, fontweight='bold')
    plt.ylabel('Produtividade Real Média', fontsize=14, fontweight='bold')
    plt.title(f'Sazonalidade da Produção - {titulo_sufixo}\n(Produtividade Real por Dia da Semana)', 
              fontsize=16, fontweight='bold', pad=20)
    plt.legend(title='Terminal', fontsize=12, title_fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
    
    plt.close()
    
    return sazonalidade


def plot_prod_temporal(terminal, df, horizonte=1):
    """
    Plota a produtividade ao longo do tempo sem agrupar por dia da semana.
    
    Parâmetros:
    -----------
    terminal : str ou list
        Código do terminal a ser filtrado (ex: 'T01') ou lista de terminais (ex: ['T01', 'T02', 'T11'])
    df : pd.DataFrame
        DataFrame com as colunas: date, terminal, produtividade_real
    
    Retorna:
    --------
    df_filtered : pd.DataFrame
        DataFrame filtrado com os dados plotados
    """
    
    if isinstance(terminal, str):
        terminais = [terminal]
        titulo_sufixo = f"Terminal {terminal}"
    elif isinstance(terminal, list):
        terminais = terminal
        if len(terminais) == 1:
            titulo_sufixo = f"Terminal {terminais[0]}"
        else:
            titulo_sufixo = "Múltiplos Terminais"
    else:
        raise ValueError("O parâmetro 'terminal' deve ser uma string ou uma lista de strings")
    
    df_filtered = df[df['terminal'].isin(terminais)].copy()
    df_filtered = df_filtered[df_filtered['horizonte']==horizonte].copy()

    if df_filtered.empty:
        print(f"Atenção: Nenhum dado encontrado para o(s) terminal(is) {terminais}")
        return None
    
    df_filtered['date'] = pd.to_datetime(df_filtered['date'])
    
    df_filtered = df_filtered.sort_values('date')
    
    dias_pt = {
        'Monday': 'Seg',
        'Tuesday': 'Ter',
        'Wednesday': 'Qua',
        'Thursday': 'Qui',
        'Friday': 'Sex',
        'Saturday': 'Sáb',
        'Sunday': 'Dom'
    }
    df_filtered['dia_semana'] = df_filtered['date'].dt.day_name()
    df_filtered['dia_semana_pt'] = df_filtered['dia_semana'].map(dias_pt)
    df_filtered['is_sunday'] = df_filtered['dia_semana'] == 'Sunday'
    
    df_filtered['data_label'] = df_filtered['date'].dt.strftime('%d/%m') + '\n' + df_filtered['dia_semana_pt']
    
    # print(f"Dados Temporais do(s) Terminal(is) {terminais}:")
    # print("="*60)
    # print(df_filtered[['date', 'terminal', 'produtividade_real', 'dia_semana_pt', 'is_sunday']])
    # print("\n")
    
    fig, ax = plt.subplots(figsize=(18, 9))
    sns.set_style("whitegrid")
    
    colors = plt.cm.Set2(range(len(terminais)))
    
    datas_unicas_df = df_filtered[['date', 'data_label', 'is_sunday']].drop_duplicates().sort_values('date').reset_index(drop=True)
    all_labels = datas_unicas_df['data_label'].tolist()
    
    for idx, term in enumerate(terminais):
        terminal_data = df_filtered[df_filtered['terminal'] == term].copy()
        
        if terminal_data.empty:
            print(f"Aviso: Nenhum dado encontrado para o terminal {term}")
            continue
        
        terminal_data = terminal_data.sort_values('date')
        
        x_indices = [all_labels.index(label) for label in terminal_data['data_label']]
        
        ax.plot(x_indices, 
                terminal_data['produtividade_real'],
                marker='o', 
                linewidth=2.5,
                markersize=10,
                label=term,
                color=colors[idx])
    
    domingo_added_to_legend = False
    for i, row in datas_unicas_df.iterrows():
        if row['is_sunday']:
            ax.axvline(x=i, 
                      color='red', 
                      linestyle='--', 
                      linewidth=2, 
                      alpha=0.7,
                      label='Domingo' if not domingo_added_to_legend else '')
            domingo_added_to_legend = True
    
    # ax.set_xticks(range(len(all_labels)))
    # ax.set_xticklabels(all_labels, rotation=45, ha='right', fontsize=10)
    
    ax.set_xlabel('Data', fontsize=14, fontweight='bold')
    ax.set_ylabel('Produtividade Real', fontsize=14, fontweight='bold')
    ax.set_title(f'Evolução Temporal da Produtividade - {titulo_sufixo}\n(Produtividade Real por Data)', 
                 fontsize=16, fontweight='bold', pad=20)
    
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), title='Terminal', fontsize=12, title_fontsize=13, loc='best')
    
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    plt.close()

    
    return df_filtered


"""
SOLUÇÃO CORRETA PARA DATA LEAKAGE COM HORIZONTES

PROBLEMA:
- Dia 18, horizonte 5 → produtividade_real do dia 23
- Dia 19, horizonte 4 → produtividade_real do dia 23
- Dia 20, horizonte 3 → produtividade_real do dia 23

Se treinarmos com dia 18 e testarmos com dia 19, teremos leakage
Porque a produtividade_real do dia 18 (que é do dia 23) vaza info do futuro.

SOLUÇÃO:
Garantir que no conjunto de TREINO não existam dados que revelem
informações sobre o período de TESTE.
"""

def preparar_dados_sem_leakage(df):
    """
    Prepara os dados garantindo que não haja leakage.
    
    A ideia é: para cada linha, calcular qual é a 'data_target' 
    (a data real que estamos prevendo).
    """
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Aplicar Label Encoding em colunas string
    le_terminal = LabelEncoder()
    df['terminal_encoded'] = le_terminal.fit_transform(df['terminal'])
    
    # Calcular a data real que estamos prevendo
    # data_target = data + horizonte dias
    df['date_target'] = df['date'] + pd.to_timedelta(df['horizonte'], unit='D')
    
    return df, le_terminal


def split_temporal_sem_leakage(df, test_size=0.2):
    """
    Faz split temporal garantindo que não haja leakage.
    
    Regra: Se data_target do treino >= data do teste, há leakage!
    
    Exemplo:
    - Treino vai até 2025-07-20
    - Se houver linha no treino com horizonte 5, date=2025-07-16, 
      date_target=2025-07-21 → LEAKAGE! (21 > 20)
    - Solução: Remover do treino todas as linhas onde date_target > data_corte
    """
    
    df = df.sort_values('date')
    
    # Encontrar data de corte
    n = len(df['date'].unique())
    n_train = int(n * (1 - test_size))
    datas_unicas = sorted(df['date'].unique())
    data_corte = datas_unicas[n_train - 1]
    
    print(f"\n{'='*70}")
    print(f"SPLIT TEMPORAL SEM LEAKAGE")
    print(f"{'='*70}")
    print(f"Data de corte: {data_corte.date()}")
    
    # IMPORTANTE: Remover do treino linhas que vazam info do teste
    # Treino: date <= data_corte AND date_target <= data_corte
    df_train = df[(df['date'] <= data_corte) & (df['date_target'] <= data_corte)].copy()
    
    # Teste: date > data_corte
    df_test = df[df['date'] > data_corte].copy()
    
    print(f"Treino: {len(df_train)} linhas (datas até {df_train['date'].max().date()})")
    print(f"  - Última date_target no treino: {df_train['date_target'].max().date()}")
    print(f"Teste:  {len(df_test)} linhas (datas a partir de {df_test['date'].min().date()})")
    print(f"  - Primeira date no teste: {df_test['date'].min().date()}")
    
    # Verificar se há leakage
    leakage = df_train['date_target'].max() > df_test['date'].min()
    print(f"\n{'HÁ LEAKAGE!' if leakage else ' SEM LEAKAGE!'}")
    print(f"{'='*70}\n")
    
    return df_train, df_test


def treinar_modelo_sem_leakage(df):
    """
    Treina modelo com split correto.
    """
    
    # Preparar dados e aplicar encoding
    df, le_terminal = preparar_dados_sem_leakage(df)
    
    df_train, df_test = split_temporal_sem_leakage(df, test_size=0.3)
    
    feature_cols = ['produtividade_media', 'horizonte', 'terminal_encoded', 'avg_idle_time_hours', 'fim_de_semana', 
                    'unload_count', 'horas', 'saldo_fiscal_ponderado_descarga','indice_descarga_porto_d-1', 'fila_sum',
                    'carregando_sum', 'max_tempo_fila', 'max_tempo_carregando','chuva observada_mm_d0'] 

    X_train = df_train[feature_cols]
    y_train = df_train['produtividade_real']
    X_test = df_test[feature_cols]
    y_test = df_test['produtividade_real']
    
    # Treinar modelo
    print("Treinando Random Forest...")
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # Predições
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"\n{'='*70}")
    print(f"RESULTADOS")
    print(f"{'='*70}")
    print(f"MAE:  {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R²:   {r2:.4f}")
    print(f"{'='*70}\n")
    
    df_test_result = df_test.copy()
    df_test_result['y_pred'] = y_pred
    
    print("\nDesempenho por HORIZONTE:")
    print("-" * 70)
    for h in sorted(df_test_result['horizonte'].unique()):
        df_h = df_test_result[df_test_result['horizonte'] == h]
        mae_h = mean_absolute_error(df_h['produtividade_real'], df_h['y_pred'])
        r2_h = r2_score(df_h['produtividade_real'], df_h['y_pred'])
        print(f"Horizonte {h}: MAE={mae_h:.6f}, R²={r2_h:.4f} ({len(df_h)} amostras)")
    
    print("\n" + "="*70)
    print("IMPORTÂNCIA DAS FEATURES")
    print("="*70)
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for idx, row in feature_importance.iterrows():
        print(f"{row['feature']:40s} {row['importance']:.6f}")
    print("="*70 + "\n")
    
    df_test['produtividade_prevista'] = y_pred
    df_test['y_pred'] = df_test['produtividade_prevista'].copy()
    df_test['y_true'] = df_test['produtividade_real'].copy()

    df_test['model_name'] = 'RandomForest'
    df_test['erro_modelo'] = (df_test['produtividade_prevista'] - df_test['produtividade_real']).abs()


    return model, le_terminal, df_train, df_test


def criar_dataframe_comparacao(df_test, y_pred, model_name='RandomForest'):
    """
    Cria DataFrame de comparação entre modelo e baseline.
    Returns:
    --------
    df_comparacao : DataFrame
        DataFrame com colunas ['date', 'terminal', 'horizonte', 'y_pred', 'y_true', 
                                'model_name', 'erro_modelo', 'baseline', 'baseline_erro']
    """
    
    df_comparacao = pd.DataFrame({
        'date': df_test['date'].values,
        'terminal': df_test['terminal'].values,
        'horizonte': df_test['horizonte'].values,
        'y_true': df_test['produtividade_real'].values,
        'y_pred': y_pred,
        'model_name': model_name
    })
    
    df_comparacao['baseline'] = df_test['produtividade_media'].values
    
    df_comparacao['erro_modelo'] = df_comparacao['y_true'] - df_comparacao['y_pred']
    df_comparacao['baseline_erro'] = df_comparacao['y_true'] - df_comparacao['baseline']
    
    return df_comparacao


def calcular_metricas_gerais(df_comparacao):
    """
    Calcula métricas gerais e retorna como DataFrame.
    
    Returns:
    --------
    df_metricas : DataFrame
        Tabela com métricas do modelo, baseline e melhoria
    """
    
    y_true = df_comparacao['y_true']
    y_pred = df_comparacao['y_pred']
    baseline = df_comparacao['baseline']
    
    # Métricas do modelo
    mae_modelo = mean_absolute_error(y_true, y_pred)
    rmse_modelo = np.sqrt(mean_squared_error(y_true, y_pred))
    r2_modelo = r2_score(y_true, y_pred)
    
    # Métricas do baseline
    mae_baseline = mean_absolute_error(y_true, baseline)
    rmse_baseline = np.sqrt(mean_squared_error(y_true, baseline))
    r2_baseline = r2_score(y_true, baseline)
    
    # Melhoria percentual
    melhoria_mae = ((mae_baseline - mae_modelo) / mae_baseline) * 100
    melhoria_rmse = ((rmse_baseline - rmse_modelo) / rmse_baseline) * 100
    melhoria_r2 = r2_modelo - r2_baseline
    
    df_metricas = pd.DataFrame({
        'Métrica': ['MAE', 'RMSE', 'R²'],
        'Modelo': [mae_modelo, rmse_modelo, r2_modelo],
        'Baseline': [mae_baseline, rmse_baseline, r2_baseline],
        'Melhoria (%)': [melhoria_mae, melhoria_rmse, melhoria_r2],
 
    })
    
    return df_metricas


def analise_por_horizonte(df_comparacao):
   
    resultados = []
    
    for h in sorted(df_comparacao['horizonte'].unique()):
        df_h = df_comparacao[df_comparacao['horizonte'] == h]
        
        y_true = df_h['y_true']
        y_pred = df_h['y_pred']
        baseline = df_h['baseline']
        
        mae_modelo = mean_absolute_error(y_true, y_pred)
        mae_baseline = mean_absolute_error(y_true, baseline)
        rmse_modelo = np.sqrt(mean_squared_error(y_true, y_pred))
        rmse_baseline = np.sqrt(mean_squared_error(y_true, baseline))
        r2_modelo = r2_score(y_true, y_pred)
        r2_baseline = r2_score(y_true, baseline)
        
        melhoria_mae = ((mae_baseline - mae_modelo) / mae_baseline) * 100
        melhoria_rmse = ((rmse_baseline - rmse_modelo) / rmse_baseline) * 100
        melhoria_r2 = r2_modelo - r2_baseline
        
        resultados.append({
            'horizonte': h,
            'n_amostras': len(df_h),
            'mae_modelo': mae_modelo,
            'mae_baseline': mae_baseline,
            'rmse_modelo': rmse_modelo,
            'rmse_baseline': rmse_baseline,
            'r2_modelo': r2_modelo,
            'r2_baseline': r2_baseline,
            'melhoria_mae_%': melhoria_mae,
            'melhoria_rmse_%': melhoria_rmse,
            'melhoria_r2': melhoria_r2,
        })
    
    df_horizonte = pd.DataFrame(resultados)
    
    return df_horizonte


def analise_por_terminal(df_comparacao, n_amostras_min):
    resultados = []
    
    for t in sorted(df_comparacao['terminal'].unique()):
        df_t = df_comparacao[df_comparacao['terminal'] == t]
        
        y_true = df_t['y_true']
        y_pred = df_t['y_pred']
        baseline = df_t['baseline']
        
        mae_modelo = mean_absolute_error(y_true, y_pred)
        mae_baseline = mean_absolute_error(y_true, baseline)
        rmse_modelo = np.sqrt(mean_squared_error(y_true, y_pred))
        rmse_baseline = np.sqrt(mean_squared_error(y_true, baseline))
        r2_modelo = r2_score(y_true, y_pred)
        r2_baseline = r2_score(y_true, baseline)
        
        melhoria_mae = ((mae_baseline - mae_modelo) / mae_baseline) * 100
        melhoria_rmse = ((rmse_baseline - rmse_modelo) / rmse_baseline) * 100
        melhoria_r2 = r2_modelo - r2_baseline
        
        resultados.append({
            'terminal': t,
            'n_amostras': len(df_t),
            'mae_modelo': mae_modelo,
            'mae_baseline': mae_baseline,
            'rmse_modelo': rmse_modelo,
            'rmse_baseline': rmse_baseline,
            'r2_modelo': r2_modelo,
            'r2_baseline': r2_baseline,
            'melhoria_mae_%': melhoria_mae,
            'melhoria_rmse_%': melhoria_rmse,
            'melhoria_r2': melhoria_r2,
        })
    
    df_terminal = pd.DataFrame(resultados)
    df_terminal = df_terminal[df_terminal['n_amostras']>=n_amostras_min]
    df_terminal = df_terminal.sort_values(by='melhoria_rmse_%')
    
    return df_terminal


def resumo_executivo(df_metricas, df_horizonte, df_terminal):
 
    melhoria_geral = df_metricas[df_metricas['Métrica'] == 'MAE']['Melhoria (%)'].values[0]
    
    # Melhor e pior horizonte
    melhor_horizonte = df_horizonte.loc[df_horizonte['melhoria_mae_%'].idxmax()]
    pior_horizonte = df_horizonte.loc[df_horizonte['melhoria_mae_%'].idxmin()]
    
    # Melhor e pior terminal
    melhor_terminal = df_terminal.loc[df_terminal['melhoria_mae_%'].idxmax()]
    pior_terminal = df_terminal.loc[df_terminal['melhoria_mae_%'].idxmin()]
    
    # % de horizontes com melhoria
    pct_horizonte_melhoria = (df_horizonte['melhoria_mae_%'] > 0).sum() / len(df_horizonte) * 100
    
    # % de terminais com melhoria
    pct_terminal_melhoria = (df_terminal['melhoria_mae_%'] > 0).sum() / len(df_terminal) * 100
    
    resumo_data = {
        'Indicador': [
            'Melhoria Geral MAE (%)',
            'Horizontes com Melhoria (%)',
            'Terminais com Melhoria (%)',
            'Melhor Horizonte',
            'Melhoria Melhor Horizonte (%)',
            'Pior Horizonte',
            'Melhoria Pior Horizonte (%)',
            'Melhor Terminal',
            'Melhoria Melhor Terminal (%)',
            'Pior Terminal',
            'Melhoria Pior Terminal (%)'
        ],
        'Valor': [
            f"{melhoria_geral:.2f}",
            f"{pct_horizonte_melhoria:.1f}",
            f"{pct_terminal_melhoria:.1f}",
            f"{melhor_horizonte['horizonte']}",
            f"{melhor_horizonte['melhoria_mae_%']:.2f}",
            f"{pior_horizonte['horizonte']}",
            f"{pior_horizonte['melhoria_mae_%']:.2f}",
            f"{melhor_terminal['terminal']}",
            f"{melhor_terminal['melhoria_mae_%']:.2f}",
            f"{pior_terminal['terminal']}",
            f"{pior_terminal['melhoria_mae_%']:.2f}"
        ]
    }
    
    df_resumo = pd.DataFrame(resumo_data)
    
    return df_resumo


def exportar_resultados_excel(df_comparacao, df_metricas, df_horizonte, df_terminal, df_resumo, filename='comparacao_completa'):
    """
    Exporta todos os resultados para Excel com múltiplas abas.
    """
    
    with pd.ExcelWriter(f'{filename}.xlsx', engine='openpyxl') as writer:
        
        # Aba 1: Resumo Executivo
        df_resumo.to_excel(writer, sheet_name='Resumo Executivo', index=False)
        
        # Aba 2: Métricas Gerais
        df_metricas.to_excel(writer, sheet_name='Métricas Gerais', index=False)
        
        # Aba 3: Análise por Horizonte
        df_horizonte.to_excel(writer, sheet_name='Por Horizonte', index=False)
        
        # Aba 4: Análise por Terminal
        df_terminal.to_excel(writer, sheet_name='Por Terminal', index=False)
        
        # Aba 6: Dados Completos
        df_comparacao.to_excel(writer, sheet_name='Dados Completos', index=False)
    
    print(f" Resultados exportados para: {filename}.xlsx")


def comparacao_completa(df_test, y_pred, model_name='RandomForest', exportar=True, filename='comparacao_completa', amostras_minimo=10):
    """
    Executa comparação completa entre modelo e baseline.
    Retorna todos os DataFrames como tabelas.
    
    Returns:
    --------
    resultados : dict
        Dicionário contendo todos os DataFrames:
        - 'comparacao': DataFrame completo com todas as predições
        - 'metricas': Métricas gerais
        - 'horizonte': Análise por horizonte
        - 'terminal': Análise por terminal
        - 'cruzado': Análise cruzada horizonte x terminal
        - 'resumo': Resumo executivo
    """
    
    # Criar DataFrame de comparação
    df_comparacao = criar_dataframe_comparacao(df_test, y_pred, model_name)
    
    #  Calcular métricas gerais
    df_metricas = calcular_metricas_gerais(df_comparacao)
    
    # Análise por horizonte
    df_horizonte = analise_por_horizonte(df_comparacao)
    
    # Análise por terminal
    df_terminal = analise_por_terminal(df_comparacao, amostras_minimo)
    
    # Resumo executivo
    df_resumo = resumo_executivo(df_metricas, df_horizonte, df_terminal)
    
    if exportar:
        exportar_resultados_excel(df_comparacao, df_metricas, df_horizonte, 
                                 df_terminal, df_resumo, filename)
    
    resultados = {
        'comparacao': df_comparacao,
        'metricas': df_metricas,
        'horizonte': df_horizonte,
        'terminal': df_terminal,
        'resumo': df_resumo
    }
    
    return resultados


# ============================================================================
# FUNÇÕES AUXILIARES PARA VISUALIZAÇÃO EM NOTEBOOK
# ============================================================================

def exibir_resultado_formatado(df, titulo, max_rows=None):
    """
    Exibe DataFrame formatado com título.
    """
    print("\n" + "="*80)
    print(f"{titulo}")
    print("="*80)
    
    if max_rows:
        print(df.head(max_rows).to_string(index=False))
        if len(df) > max_rows:
            print(f"\n... ({len(df) - max_rows} linhas ocultas)")
    else:
        print(df.to_string(index=False))
    
    print("="*80 + "\n")


def exibir_todos_resultados(resultados):
    """
    Exibe todos os resultados formatados.
    """
    
    exibir_resultado_formatado(resultados['resumo'], " RESUMO EXECUTIVO")
    exibir_resultado_formatado(resultados['metricas'], " MÉTRICAS GERAIS")
    exibir_resultado_formatado(resultados['horizonte'], " ANÁLISE POR HORIZONTE")
    exibir_resultado_formatado(resultados['terminal'], " ANÁLISE POR TERMINAL")
    exibir_resultado_formatado(resultados['comparacao'], " DADOS COMPLETOS (amostra)", max_rows=10)


def add_labels(bars, ax, fmt="{:.2f}"):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2 , height),
            xytext=(0, 3),  # deslocamento vertical
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8
        )

def plot_horizonte(df_h):
    x = np.arange(len(df_h))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10,5))

    bars_baseline = ax.bar(
        x - width/2,
        df_h["rmse_baseline"],
        width,
        label="Baseline"
    )

    bars_modelo = ax.bar(
        x + width/2,
        df_h["rmse_modelo"],
        width,
        label="Modelo"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df_h["horizonte"])
    ax.set_xlabel("Horizonte")
    ax.set_ylabel("RMSE")

    ax.set_title(
        "RMSE por Horizonte — Modelo vs Baseline\n"
        "Comparação do erro médio quadrático por passo de previsão (quanto menor, melhor)",
        fontsize=12
    )

    ax.legend()

    add_labels(bars_baseline, ax)
    add_labels(bars_modelo, ax)

    plt.tight_layout()
    plt.show()
def plot_terminal(df_t):
    df_t = df_t.sort_values("rmse_baseline")

    x = np.arange(len(df_t))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14,6))

    bars_baseline = ax.bar(
        x - width/2,
        df_t["rmse_baseline"],
        width,
        label="Baseline"
    )

    bars_modelo = ax.bar(
        x + width/2,
        df_t["rmse_modelo"],
        width,
        label="Modelo"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(df_t["terminal"], rotation=0)
    ax.set_xlabel("Terminal")
    ax.set_ylabel("RMSE")

    ax.set_title(
        "RMSE por Terminal — Modelo vs Baseline\n"
        "Avaliação do erro médio quadrático por terminal (quanto menor, melhor)\n Terminais com menos de 10 amostras foram removidos",
        fontsize=12
    )

    ax.legend()

    add_labels(bars_baseline, ax)
    add_labels(bars_modelo, ax)

    plt.tight_layout()
    plt.show()
