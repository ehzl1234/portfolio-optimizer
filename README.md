# 💼 Portfolio Optimizer

Modern Portfolio Theory implementation with Mean-Variance Optimization and Efficient Frontier visualization.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![yfinance](https://img.shields.io/badge/yfinance-Real_Data-green.svg)

## 🎯 Features

- **Mean-Variance Optimization**: Find optimal asset allocation
- **Efficient Frontier**: Visualize risk-return tradeoff
- **Multiple Strategies**: Min Volatility, Max Sharpe, Risk Parity
- **Monte Carlo Simulation**: Random portfolio generation
- **Correlation Analysis**: Asset correlation heatmap

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run app/dashboard.py
```

## 📊 Optimization Methods

### 1. Minimum Volatility
Find the portfolio with lowest risk for a given set of assets.

### 2. Maximum Sharpe Ratio
Optimize risk-adjusted returns (Sharpe = (Return - Rf) / Volatility).

### 3. Risk Parity
Equal risk contribution from each asset.

## 📈 Efficient Frontier

The efficient frontier shows all optimal portfolios that offer the highest expected return for a defined level of risk.

## 📁 Project Structure

```
portfolio-optimizer/
├── app/
│   └── dashboard.py    # Streamlit interface
├── src/
│   └── optimizer.py    # Optimization algorithms
└── requirements.txt
```

## 👤 Author

**Firdaus** - Quant Developer | [@ehzl1234](https://github.com/ehzl1234)
