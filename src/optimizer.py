"""
Portfolio Optimization using Modern Portfolio Theory.
Implements Mean-Variance Optimization and Efficient Frontier.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from scipy.optimize import minimize
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class PortfolioStats:
    """Portfolio performance statistics."""
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe_ratio: float
    assets: List[str]


class PortfolioOptimizer:
    """
    Mean-Variance Portfolio Optimization (Markowitz).
    """
    
    def __init__(self, symbols: List[str], period: str = "5y"):
        self.symbols = symbols
        self.period = period
        self.data = None
        self.returns = None
        self.mean_returns = None
        self.cov_matrix = None
        self.risk_free_rate = 0.05  # 5% annual
    
    def fetch_data(self) -> pd.DataFrame:
        """Fetch price data for all symbols."""
        data = {}
        for symbol in self.symbols:
            try:
                ticker = yf.Ticker(symbol)
                hist = ticker.history(period=self.period)
                data[symbol] = hist['Close']
            except Exception as e:
                print(f"Error fetching {symbol}: {e}")
        
        self.data = pd.DataFrame(data).dropna()
        self.returns = self.data.pct_change().dropna()
        self.mean_returns = self.returns.mean() * 252  # Annualized
        self.cov_matrix = self.returns.cov() * 252  # Annualized
        
        return self.data
    
    def portfolio_performance(self, weights: np.ndarray) -> Tuple[float, float, float]:
        """
        Calculate portfolio return, volatility, and Sharpe ratio.
        """
        returns = np.dot(weights, self.mean_returns)
        volatility = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        sharpe = (returns - self.risk_free_rate) / volatility
        return returns, volatility, sharpe
    
    def minimize_volatility(self) -> PortfolioStats:
        """
        Find the minimum volatility portfolio.
        """
        n = len(self.symbols)
        args = (self.mean_returns, self.cov_matrix)
        
        def volatility(weights, mean_returns, cov_matrix):
            return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        bounds = tuple((0, 1) for _ in range(n))
        initial = np.array([1/n] * n)
        
        result = minimize(volatility, initial, args=(self.mean_returns, self.cov_matrix),
                         method='SLSQP', bounds=bounds, constraints=constraints)
        
        ret, vol, sharpe = self.portfolio_performance(result.x)
        return PortfolioStats(result.x, ret, vol, sharpe, self.symbols)
    
    def maximize_sharpe(self) -> PortfolioStats:
        """
        Find the maximum Sharpe ratio portfolio.
        """
        n = len(self.symbols)
        
        def neg_sharpe(weights, mean_returns, cov_matrix, rf):
            returns = np.dot(weights, mean_returns)
            volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            return -(returns - rf) / volatility
        
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        bounds = tuple((0, 1) for _ in range(n))
        initial = np.array([1/n] * n)
        
        result = minimize(neg_sharpe, initial,
                         args=(self.mean_returns, self.cov_matrix, self.risk_free_rate),
                         method='SLSQP', bounds=bounds, constraints=constraints)
        
        ret, vol, sharpe = self.portfolio_performance(result.x)
        return PortfolioStats(result.x, ret, vol, sharpe, self.symbols)
    
    def efficient_frontier(self, n_points: int = 50) -> pd.DataFrame:
        """
        Generate the efficient frontier.
        """
        # Get min and max returns
        min_vol_port = self.minimize_volatility()
        max_sharpe_port = self.maximize_sharpe()
        
        target_returns = np.linspace(min_vol_port.expected_return, 
                                     max(self.mean_returns) * 0.95, n_points)
        
        efficient_portfolios = []
        n = len(self.symbols)
        
        for target in target_returns:
            def volatility(weights):
                return np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
            
            constraints = [
                {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                {'type': 'eq', 'fun': lambda x, t=target: np.dot(x, self.mean_returns) - t}
            ]
            bounds = tuple((0, 1) for _ in range(n))
            initial = np.array([1/n] * n)
            
            result = minimize(volatility, initial, method='SLSQP',
                            bounds=bounds, constraints=constraints)
            
            if result.success:
                ret, vol, sharpe = self.portfolio_performance(result.x)
                efficient_portfolios.append({
                    'return': ret,
                    'volatility': vol,
                    'sharpe': sharpe,
                    'weights': result.x
                })
        
        return pd.DataFrame(efficient_portfolios)
    
    def random_portfolios(self, n_portfolios: int = 5000) -> pd.DataFrame:
        """
        Generate random portfolios for Monte Carlo simulation.
        """
        results = []
        n = len(self.symbols)
        
        for _ in range(n_portfolios):
            weights = np.random.random(n)
            weights /= np.sum(weights)
            ret, vol, sharpe = self.portfolio_performance(weights)
            results.append({
                'return': ret,
                'volatility': vol,
                'sharpe': sharpe
            })
        
        return pd.DataFrame(results)
    
    def risk_parity(self) -> PortfolioStats:
        """
        Calculate risk parity weights (equal risk contribution).
        """
        n = len(self.symbols)
        
        def risk_budget_objective(weights, cov_matrix):
            portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
            marginal_risk = np.dot(cov_matrix, weights) / portfolio_vol
            risk_contribution = weights * marginal_risk
            target_risk = portfolio_vol / n
            return np.sum((risk_contribution - target_risk) ** 2)
        
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        bounds = tuple((0.01, 1) for _ in range(n))
        initial = np.array([1/n] * n)
        
        result = minimize(risk_budget_objective, initial, args=(self.cov_matrix,),
                         method='SLSQP', bounds=bounds, constraints=constraints)
        
        ret, vol, sharpe = self.portfolio_performance(result.x)
        return PortfolioStats(result.x, ret, vol, sharpe, self.symbols)


def main():
    print("=" * 60)
    print("PORTFOLIO OPTIMIZER")
    print("=" * 60)
    
    # Tech stocks portfolio
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"]
    
    optimizer = PortfolioOptimizer(symbols)
    data = optimizer.fetch_data()
    
    print(f"\nData: {len(data)} days, {len(symbols)} assets")
    
    # Optimize
    min_vol = optimizer.minimize_volatility()
    max_sharpe = optimizer.maximize_sharpe()
    risk_parity = optimizer.risk_parity()
    
    print("\n--- Minimum Volatility Portfolio ---")
    print(f"Return: {min_vol.expected_return:.2%}")
    print(f"Volatility: {min_vol.volatility:.2%}")
    print(f"Sharpe: {min_vol.sharpe_ratio:.2f}")
    
    print("\n--- Maximum Sharpe Portfolio ---")
    print(f"Return: {max_sharpe.expected_return:.2%}")
    print(f"Volatility: {max_sharpe.volatility:.2%}")
    print(f"Sharpe: {max_sharpe.sharpe_ratio:.2f}")
    
    print("\nWeights:")
    for asset, weight in zip(symbols, max_sharpe.weights):
        if weight > 0.01:
            print(f"  {asset}: {weight:.1%}")


if __name__ == "__main__":
    main()
