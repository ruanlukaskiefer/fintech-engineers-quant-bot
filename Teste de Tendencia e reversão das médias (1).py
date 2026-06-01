#!/usr/bin/env python
# coding: utf-8

# In[2]:


pip install yfinance


# In[4]:


import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------- 1. Baixar dados --------
tickers = ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "BBDC4.SA", "ABEV3.SA", "^BVSP"]
data = yf.download(tickers, start="2018-01-01", auto_adjust=True)["Close"]

# Verificar quais tickers foram baixados com sucesso
print("Tickers disponíveis:", data.columns.tolist())

# Separar benchmark e ações de forma segura
if "^BVSP" in data.columns:
    ibov = data["^BVSP"]
    stocks = data.drop(columns="^BVSP")
else:
    print("AVISO: ^BVSP não foi baixado. Tentando novamente...")
    # Tentar baixar IBOV separadamente
    ibov = yf.download("^BVSP", start="2018-01-01", auto_adjust=True)["Close"]
    stocks = data

# Remover colunas com muitos valores NaN
stocks = stocks.dropna(axis=1, thresh=len(stocks)*0.8)
print(f"Ações utilizadas: {stocks.columns.tolist()}")

# -------- 2. Calcular retornos --------
returns = stocks.pct_change().dropna()
ibov_returns = ibov.pct_change().dropna()

# -------- 3. Estratégia Trend Following --------
ma_short = stocks.rolling(50).mean()
ma_long = stocks.rolling(200).mean()
signal_trend = (ma_short > ma_long).astype(int)

# -------- 4. Estratégia Mean Reversion --------
zscore = (stocks - stocks.rolling(20).mean()) / stocks.rolling(20).std()
signal_mean = (zscore < -2).astype(int) - (zscore > 2).astype(int)

# -------- 5. Combinar sinais --------
positions = (signal_trend + signal_mean).clip(-1, 1)

# -------- 6. Retornos da estratégia --------
strategy_returns = (positions.shift(1) * returns).mean(axis=1)
cumulative_strategy = (1 + strategy_returns).cumprod()
cumulative_ibov = (1 + ibov_returns).cumprod()

# -------- 7. Métricas --------
def performance_metrics(ret):
    ret_clean = ret.dropna()
    if len(ret_clean) == 0:
        return {"CAGR": 0, "Sharpe": 0, "MaxDD": 0}
    
    cagr = (1 + ret_clean).prod()**(252/len(ret_clean)) - 1
    sharpe = np.mean(ret_clean) / np.std(ret_clean) * np.sqrt(252) if np.std(ret_clean) > 0 else 0
    cummax = (1+ret_clean).cumprod().cummax()
    drawdown = (1+ret_clean).cumprod()/cummax - 1
    max_dd = drawdown.min()
    return {"CAGR": cagr, "Sharpe": sharpe, "MaxDD": max_dd}

metrics_strategy = performance_metrics(strategy_returns)
metrics_ibov = performance_metrics(ibov_returns)

# -------- 8. Visualização --------
plt.figure(figsize=(12,6))
cumulative_strategy.plot(label="FinTech EEL Strategy", linewidth=2)
cumulative_ibov.plot(label="IBOV", linewidth=2, alpha=0.7)
plt.title("Backtest - FinTech EEL vs Ibovespa", fontsize=14)
plt.ylabel("Retorno Acumulado")
plt.xlabel("Data")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\n=== MÉTRICAS DA ESTRATÉGIA ===")
for k, v in metrics_strategy.items():
    print(f"{k}: {v:.2%}" if k != "Sharpe" else f"{k}: {v:.2f}")

print("\n=== MÉTRICAS DO IBOVESPA ===")
for k, v in metrics_ibov.items():
    print(f"{k}: {v:.2%}" if k != "Sharpe" else f"{k}: {v:.2f}")


# In[9]:


import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Baixar dados ---
tickers = ['ABEV3.SA', 'BBDC4.SA', 'ITUB4.SA', 'PETR4.SA', 'VALE3.SA']
benchmark = '^BVSP'

# Adicionar auto_adjust=True para usar Close ao invés de Adj Close
data = yf.download(tickers + [benchmark], start="2018-01-01", end="2025-09-01", auto_adjust=True)

# Extrair preços de fechamento
prices_all = data['Close']

# Separar ações e benchmark
prices = prices_all[tickers]
ibov = prices_all[benchmark]

# Remover NaN e alinhar datas
prices = prices.dropna()
ibov = ibov.dropna()

# Alinhar ambos nas mesmas datas
common_dates = prices.index.intersection(ibov.index)
prices = prices.loc[common_dates]
ibov = ibov.loc[common_dates]

print(f"Período analisado: {prices.index[0]} até {prices.index[-1]}")
print(f"Ações disponíveis: {prices.columns.tolist()}")
print(f"Total de dias: {len(prices)}")

# --- Retornos ---
returns = prices.pct_change()
ibov_returns = ibov.pct_change()

# --- Trend Following (Média Móvel 50 x 200) ---
ma_short = prices.rolling(50).mean()
ma_long = prices.rolling(200).mean()
trend_signal = (ma_short > ma_long).astype(int)

# --- Mean Reversion (Z-score) ---
zscore = (prices - prices.rolling(20).mean()) / prices.rolling(20).std()
meanrev_signal = (-zscore).apply(np.sign)

# --- Factor Investing ---
# Momentum: retorno 6 meses (126 dias úteis)
momentum = prices.pct_change(126)
momentum_rank = momentum.rank(axis=1, pct=True)

# Volatilidade: desvio padrão 6 meses (quanto menor, melhor → invertido)
volatility = returns.rolling(126).std()
volatility_rank = (1 - volatility.rank(axis=1, pct=True))

# Score do fator = média de momentum e baixa volatilidade
factor_score = 0.5 * momentum_rank + 0.5 * volatility_rank

# --- Combinação dos sinais ---
# pesos: 40% trend, 30% mean rev, 30% factors
combined_score = 0.4 * trend_signal + 0.3 * meanrev_signal + 0.3 * factor_score

# Normalizar pesos para somar 1 em cada linha
row_sums = combined_score.sum(axis=1).replace(0, 1)
combined_signal = combined_score.div(row_sums, axis=0).fillna(0)

# --- Estratégia ---
# Calcular retornos da estratégia
strategy_returns = (combined_signal.shift(1) * returns).sum(axis=1)

# Remover NaN de ambos os retornos JUNTOS para manter alinhamento
valid_idx = strategy_returns.notna() & ibov_returns.notna()
strategy_returns_clean = strategy_returns[valid_idx]
ibov_returns_clean = ibov_returns[valid_idx]

print(f"\nPeríodo do backtest (após filtros): {strategy_returns_clean.index[0]} até {strategy_returns_clean.index[-1]}")
print(f"Dias negociados: {len(strategy_returns_clean)}")

# Curvas acumuladas
strategy_curve = (1 + strategy_returns_clean).cumprod()
ibov_curve = (1 + ibov_returns_clean).cumprod()

# --- Plot ---
plt.figure(figsize=(12,7))
plt.plot(strategy_curve, label="FinTech EEL Strategy (com Factors)", linewidth=2, color='#2E86AB')
plt.plot(ibov_curve, label="Ibovespa", linewidth=2, alpha=0.7, color='#A23B72')
plt.legend(fontsize=12, loc='best')
plt.title("Backtest - FinTech EEL vs Ibovespa", fontsize=14, fontweight='bold')
plt.ylabel("Retorno Acumulado (Base 1.0)", fontsize=12)
plt.xlabel("Data", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --- Métricas ---
def metrics(returns):
    if len(returns) == 0:
        return 0, 0, 0
    
    curve = (1 + returns).cumprod()
    
    # CAGR
    total_days = len(returns)
    years = total_days / 252
    cagr = (curve.iloc[-1]**(1/years) - 1) * 100 if years > 0 else 0
    
    # Sharpe
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
    
    # Max Drawdown
    cummax = curve.cummax()
    drawdown = (curve / cummax) - 1
    maxdd = drawdown.min() * 100
    
    return cagr, sharpe, maxdd

cagr_s, sharpe_s, maxdd_s = metrics(strategy_returns_clean)
cagr_b, sharpe_b, maxdd_b = metrics(ibov_returns_clean)

# --- Estatísticas adicionais ---
total_return_s = (strategy_curve.iloc[-1] - 1) * 100
total_return_b = (ibov_curve.iloc[-1] - 1) * 100

print("\n" + "="*55)
print("      MÉTRICAS DA ESTRATÉGIA (com Factor Investing)    ")
print("="*55)
print(f"Retorno Total:    {total_return_s:>10.2f}%")
print(f"CAGR:             {cagr_s:>10.2f}%")
print(f"Sharpe Ratio:     {sharpe_s:>10.2f}")
print(f"Max Drawdown:     {maxdd_s:>10.2f}%")

print("\n" + "="*55)
print("              MÉTRICAS DO IBOVESPA                     ")
print("="*55)
print(f"Retorno Total:    {total_return_b:>10.2f}%")
print(f"CAGR:             {cagr_b:>10.2f}%")
print(f"Sharpe Ratio:     {sharpe_b:>10.2f}")
print(f"Max Drawdown:     {maxdd_b:>10.2f}%")

print("\n" + "="*55)
print("                  COMPARAÇÃO                           ")
print("="*55)
print(f"Alpha (CAGR):     {cagr_s - cagr_b:>10.2f}%")
print(f"Excess Sharpe:    {sharpe_s - sharpe_b:>10.2f}")
print(f"Retorno extra:    {total_return_s - total_return_b:>10.2f}%")

# Análise de ganhos/perdas
wins = (strategy_returns_clean > 0).sum()
losses = (strategy_returns_clean < 0).sum()
win_rate = wins / (wins + losses) * 100 if (wins + losses) > 0 else 0

print("\n" + "="*55)
print("            ESTATÍSTICAS DE OPERAÇÕES                  ")
print("="*55)
print(f"Dias positivos:   {wins:>10}")
print(f"Dias negativos:   {losses:>10}")
print(f"Win Rate:         {win_rate:>10.2f}%")
print(f"Melhor dia:       {strategy_returns_clean.max()*100:>10.2f}%")
print(f"Pior dia:         {strategy_returns_clean.min()*100:>10.2f}%")


# In[7]:


print("Estrutura do DataFrame:")
print(data.head())
print("\nTipo de colunas:", type(data.columns))


# In[ ]:




